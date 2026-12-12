import math
from types import SimpleNamespace
import pytest
import torch
from torch import nn
from torch.utils.data import DataLoader, RandomSampler, SequentialSampler
from modules.tokenization import BPETokenizer, SmilesTokenizer
from modules.embeddings import sinusoidal_positional_encoding, LearnablePositionalEmbedding, collate_fn, TokenEmbeddingPipeline
from modules.attention import scaled_dot_product_attention, MultiHeadAttention
from modules.transformer import TransformerEncoderBlock, TransformerEncoder
from modules.text_classifier import masked_mean_pooling, TextClassifier
from scripts import train_text as training
from bonus.b1_drift.drift_metrics import mmd_rbf, cosine_centroid_distance, sliced_wasserstein_distance
from bonus.b1_drift.drift_detector import DriftDetector
from bonus.b1_drift.embeddings_extractor import extract_embeddings


def test_bpe_roundtrip_refit_and_vocab_copy():
    tok = BPETokenizer()
    with pytest.raises(RuntimeError): tok.encode("hello")
    corpus = ["hello world", "hello there", "hello world"]
    tok.fit(corpus, 30)
    for text in corpus: assert tok.decode(tok.encode(text)) == text
    assert tok.decode(tok.encode("  hello   world  ")) == "hello world"
    copy = tok.vocab
    copy.clear()
    assert tok.vocab
    with pytest.raises(KeyError): tok.encode("ж")
    with pytest.raises(KeyError): tok.decode([100000])
    with pytest.raises(ValueError): tok.fit(corpus, 0)
    tok.fit(["abc abc"], 100)
    assert tok.decode(tok.encode("abc")) == "abc"


def test_smiles_tokens_roundtrip_unknown():
    tok = SmilesTokenizer()
    with pytest.raises(RuntimeError): tok.encode("C")
    strings = ["CC(=O)[O-]", "ClCBr", "C[C@@H](O)C", "c1cc[nH]c1"]
    assert tok.tokenize(strings[1]) == ["Cl", "C", "Br"]
    tok.fit(strings)
    assert list(tok.vocab)[:4] == tok.SPECIAL_TOKENS
    assert list(tok.vocab)[4:] == sorted(list(tok.vocab)[4:])
    for s in strings: assert tok.decode(tok.encode(s)) == s
    assert 1 in tok.encode("Xe")
    assert tok.decode([999999]) == ""


@pytest.mark.parametrize("dimension", [1, 5, 6])
def test_sinusoidal_formula(dimension):
    pe = sinusoidal_positional_encoding(7, dimension)
    expected = torch.tensor([[math.sin(p / 10000 ** (2*(j//2)/dimension)) if j % 2 == 0 else math.cos(p / 10000 ** (2*(j//2)/dimension)) for j in range(dimension)] for p in range(7)])
    torch.testing.assert_close(pe, expected)
    with pytest.raises(ValueError): sinusoidal_positional_encoding(0, dimension)


def test_collate_empty_rows_and_pad_token_value():
    ids, mask = collate_fn([[7, 0], [], [4]], pad_id=9)
    assert ids.tolist() == [[7, 0], [9, 9], [4, 9]]
    assert mask.tolist() == [[True, True], [False, False], [True, False]]
    assert ids.dtype == torch.long and mask.dtype == torch.bool
    assert collate_fn([[], []])[0].shape == (2, 0)
    with pytest.raises(ValueError): collate_fn([])


@pytest.mark.parametrize("kind", ["sinusoidal", "learnable"])
def test_embedding_pipeline_order(kind):
    module = TokenEmbeddingPipeline(20, 6, 8, pos_encoding=kind, dropout=0, layer_norm=False)
    ids = torch.tensor([[1, 2, 0]])
    raw = module.token_embedding(ids) * math.sqrt(6)
    expected = raw + module.pe[:3] if kind == "sinusoidal" else module.position_embedding(raw)
    torch.testing.assert_close(module(ids), expected)
    assert "pe" not in module.state_dict()
    with pytest.raises(ValueError): module(torch.ones(1, 9, dtype=torch.long))


def test_learnable_positions_gradient():
    module = LearnablePositionalEmbedding(4, 3)
    module(torch.zeros(2, 4, 3)).sum().backward()
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in module.parameters())
    with pytest.raises(ValueError): module(torch.zeros(1, 5, 3))


def test_attention_mask_and_gradients():
    torch.manual_seed(7)
    q = torch.randn(2, 3, 5, 4, requires_grad=True)
    k = torch.randn(2, 3, 6, 4, requires_grad=True)
    v = torch.randn(2, 3, 6, 7, requires_grad=True)
    mask = torch.tensor([True, True, True, False, False, False]).view(1, 1, 1, 6)
    output, weights = scaled_dot_product_attention(q, k, v, mask)
    reference = torch.nn.functional.scaled_dot_product_attention(q, k, v, attn_mask=mask)
    torch.testing.assert_close(output, reference)
    assert torch.count_nonzero(weights[..., 3:]) == 0
    torch.testing.assert_close(weights.sum(-1), torch.ones(2, 3, 5))
    output.square().sum().backward()
    assert all(t.grad is not None and torch.isfinite(t.grad).all() for t in (q, k, v))


def test_mha_matches_torch_and_cross_attention():
    module = MultiHeadAttention(12, 3)
    reference = nn.MultiheadAttention(12, 3, batch_first=True, dropout=0)
    with torch.no_grad():
        reference.in_proj_weight.copy_(torch.cat([module.w_q.weight, module.w_k.weight, module.w_v.weight]))
        reference.in_proj_bias.copy_(torch.cat([module.w_q.bias, module.w_k.bias, module.w_v.bias]))
        reference.out_proj.load_state_dict(module.w_o.state_dict())
    q, k, v = torch.randn(2, 4, 12), torch.randn(2, 6, 12), torch.randn(2, 6, 12)
    allowed = torch.tensor([[True, True, True, False, False, False]]).expand(2, -1)
    expected, _ = reference(q, k, v, key_padding_mask=~allowed)
    torch.testing.assert_close(module(q, k, v, allowed.unsqueeze(1)), expected)
    assert sum(p.numel() for p in module.parameters()) == 4*12*12 + 4*12
    with pytest.raises(ValueError): MultiHeadAttention(11, 3)


def test_encoder_block_residual_and_gradients():
    block = TransformerEncoderBlock(8, 2, 16, dropout=0)
    x = torch.randn(2, 4, 8, requires_grad=True)
    block(x).square().sum().backward()
    assert all(p.grad is not None for p in block.parameters())
    with torch.no_grad():
        for p in block.parameters(): p.zero_()
    torch.testing.assert_close(block(x), x)
    assert len([m for m in block.modules() if isinstance(m, nn.Dropout)]) == 3


@pytest.mark.parametrize("pooling", ["mean", "cls"])
def test_classifier_padding_invariance_and_embedding_gradient(pooling):
    torch.manual_seed(3)
    model = TextClassifier(30, 4, d_model=8, num_heads=2, d_ff=16, num_layers=2, max_len=10, pooling=pooling).eval()
    short = torch.tensor([[2, 7, 3]])
    padded = torch.tensor([[2, 7, 3, 0, 0]])
    torch.testing.assert_close(model(short), model(padded), atol=1e-6, rtol=1e-5)
    model(short).square().sum().backward()
    assert model.encoder.embedding.token_embedding.weight.grad.abs().sum() > 0
    expected = sum(p.numel() for p in model.encoder.parameters()) + 8*4 + 4
    assert sum(p.numel() for p in model.parameters()) == expected


def test_masked_pooling_empty_shapes_and_gradient():
    hidden = torch.tensor([[[1.], [3.], [100.]], [[8.], [9.], [10.]]], requires_grad=True)
    mask = torch.tensor([[True, True, False], [False, False, False]])
    pooled = masked_mean_pooling(hidden, mask)
    torch.testing.assert_close(pooled, torch.tensor([[2.], [0.]]))
    pooled.sum().backward()
    torch.testing.assert_close(hidden.grad[0, :, 0], torch.tensor([.5, .5, 0.]))
    with pytest.raises(ValueError): masked_mean_pooling(hidden, mask[:, :2])
    with pytest.raises(ValueError): TextClassifier(10, 2, pooling="bad")


class FakeBackbone(nn.Module):
    def __init__(self):
        super().__init__()
        self.config = SimpleNamespace(hidden_size=8)
        self.embedding = nn.Embedding(30, 8)
    def forward(self, input_ids, attention_mask):
        assert attention_mask is not None
        return SimpleNamespace(last_hidden_state=self.embedding(input_ids))


@pytest.mark.parametrize("freeze", [True, False])
def test_pretrained_freeze_and_pooling(monkeypatch, freeze):
    monkeypatch.setattr(training.AutoModel, "from_pretrained", lambda *a, **k: FakeBackbone())
    model = training.get_pretrained_encoder(3, freeze_backbone=freeze)
    assert all(p.requires_grad == (not freeze or name.startswith("head.")) for name, p in model.named_parameters())
    ids = torch.tensor([[2, 3, 0]])
    mask = ids != 0
    model.eval()
    hidden = model.backbone(ids, mask).last_hidden_state
    torch.testing.assert_close(model(ids, mask), model.head(hidden[:, :2].mean(1)))
    with pytest.raises(ValueError): training.PretrainedTextClassifier(FakeBackbone(), 3, pooling="bad")


class FakeSplit:
    def __init__(self, rows): self.rows = rows
    def __len__(self): return len(self.rows)
    def __getitem__(self, key): return [r[key] for r in self.rows]
    def shuffle(self, seed): return FakeSplit(list(reversed(self.rows)))
    def select(self, indices): return FakeSplit([self.rows[i] for i in indices])


@pytest.mark.parametrize("fast", [False, True])
def test_dataloaders_and_ids(monkeypatch, fast):
    data = {s: FakeSplit([{"text": "текст", "label": "alarm", "id": str(i)} for i in range(n)]) for s, n in [("train", 600), ("validation", 300), ("test", 300)]}
    tokenizer = SimpleNamespace(pad_token_id=0)
    class Tokenizer:
        pad_token_id = 0
        def __call__(self, texts, **kwargs): return {"input_ids": [[2, 4, 3] for t in texts]}
    monkeypatch.setattr(training, "load_dataset", lambda *a: data)
    train, val, test = training.get_dataloaders(Tokenizer(), batch_size=16, num_workers=0, fast=fast)
    assert len(train.dataset) == (512 if fast else 600)
    assert len(val.dataset) == (256 if fast else 300)
    assert len(test.dataset) == (256 if fast else 300)
    assert isinstance(train.sampler, RandomSampler) and train.drop_last
    assert isinstance(test.sampler, SequentialSampler) and not test.drop_last
    batch = next(iter(test))
    assert batch["input_ids"].dtype == torch.long and batch["attention_mask"].dtype == torch.bool
    assert batch["labels"].shape == (16,)


def test_train_loop_learns_and_is_reproducible():
    ids = [([i % 2 + 1], i % 2) for i in range(32)]
    loader = DataLoader(ids, batch_size=8, shuffle=False, collate_fn=lambda batch: training.batch_collate(batch, 0))
    histories = []
    for _ in range(2):
        training.set_seed(7)
        model = training.PretrainedTextClassifier(FakeBackbone(), 2, dropout=0)
        for p in model.backbone.parameters(): p.requires_grad = False
        history = training.train(model, loader, loader, epochs=3, lr=0.1, device="cuda", seed=7)
        histories.append(history)
        assert history["train_loss"][-1] < history["train_loss"][0]
        assert len(history["val_acc"]) == 3 and not model.training
    assert histories[0] == histories[1]


@pytest.mark.parametrize("metric", [mmd_rbf, cosine_centroid_distance, sliced_wasserstein_distance])
def test_drift_metrics_validation(metric):
    x = torch.randn(12, 5)
    kwargs = {"seed": 7} if metric is sliced_wasserstein_distance else {}
    same = metric(x, x, **kwargs)
    assert same.ndim == 0 and abs(float(same)) < 1e-5
    shifted = metric(x, x+3, **kwargs)
    assert shifted >= same - 1e-6
    with pytest.raises(ValueError): metric(x, torch.zeros(0, 5), **kwargs)
    with pytest.raises(ValueError): metric(x, torch.zeros(3, 4), **kwargs)


def test_swd_unequal_samples_and_rng():
    x, y = torch.randn(5, 3), torch.randn(9, 3)
    state = torch.random.get_rng_state()
    a = sliced_wasserstein_distance(x, y, seed=4)
    assert torch.equal(state, torch.random.get_rng_state())
    torch.testing.assert_close(a, sliced_wasserstein_distance(y, x, seed=4))


def test_drift_detector_threshold_and_first_window():
    detector = DriftDetector(metric="swd", window_size=2, threshold=1, metric_kwargs={"seed": 42}, step=1)
    with pytest.raises(RuntimeError): detector.detect(torch.zeros(3, 1))
    detector.fit(torch.zeros(8, 1))
    result = detector.detect(torch.cat([torch.zeros(4, 1), torch.full((4, 1), 5.)]))
    assert result["drift_detected"] and result["drift_index"] == 3
    assert len(result["distances"]) == 7
    assert detector.detect(torch.zeros(1, 1))["distances"] == []
    adaptive = DriftDetector(metric="swd", window_size=2, metric_kwargs={"seed": 42})
    adaptive.fit(torch.zeros(8, 1))
    assert adaptive._fitted_threshold == 0


def test_extract_restores_mode_and_padding():
    encoder = TransformerEncoder(30, 8, 2, 16, 1, 10).train()
    short = torch.tensor([[2, 7, 3]])
    padded = torch.tensor([[2, 7, 3, 0, 0]])
    a = extract_embeddings(encoder, short, short != 0)
    b = extract_embeddings(encoder, padded, padded != 0)
    assert encoder.training and not a.requires_grad
    torch.testing.assert_close(a, b, atol=1e-6, rtol=1e-5)
