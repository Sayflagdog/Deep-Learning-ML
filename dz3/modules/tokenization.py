"""Раздел 1a. Токенизация: BPE и SMILES"""

from __future__ import annotations

import re
from collections import Counter
from typing import ClassVar


# Задание 1.1. Byte Pair Encoding

class BPETokenizer:
    """Byte Pair Encoding токенизатор"""

    END_OF_WORD = "</w>"

    def __init__(self) -> None:
        self._vocab: dict[str, int] = {}
        self._merges: list[tuple[str, str]] = []


    def fit(self, corpus: list[str], vocab_size: int) -> None:
        """Обучает BPE-токенизатор на корпусе текстов"""
        if vocab_size < 1:
            raise ValueError("Размер словаря должен быть положительным")
        word_freqs = self._build_word_freqs(corpus)
        splits = self._init_splits(word_freqs)
        self._vocab = self._base_vocab(splits)
        self._merges = []
        while len(self._vocab) < vocab_size:
            frequencies = self._compute_pair_freqs(splits, word_freqs)
            if not frequencies:
                break
            pair = max(frequencies, key=frequencies.get)
            splits = self._merge_pair(pair, splits)
            self._merges.append(pair)
            token = ''.join(pair)
            if token not in self._vocab:
                self._vocab[token] = len(self._vocab)

    def encode(self, text: str) -> list[int]:
        """Кодирует произвольную строку в последовательность токен-id"""
        self._check_fitted()
        return [self._vocab[token] for word in text.split() for token in self._tokenize_word(word)]

    def decode(self, token_ids: list[int]) -> str:
        """Декодирует последовательность токен-id обратно в строку"""
        self._check_fitted()
        inverse = {index: token for token, index in self._vocab.items()}
        return ''.join(inverse[index] for index in token_ids).replace(self.END_OF_WORD, ' ').strip()

    @property
    def vocab(self) -> dict[str, int]:
        """Возвращает копию текущего словаря ``{токен: id}``"""
        return dict(self._vocab)


    def _check_fitted(self) -> None:
        """Бросает ``RuntimeError``, если токенизатор не обучен"""
        if not self._vocab:
            raise RuntimeError("Tokenizer is not fitted. Call fit() first.")

    @staticmethod
    def _build_word_freqs(corpus: list[str]) -> dict[str, int]:
        """Подсчитывает частоты слов в корпусе"""
        freq: Counter[str] = Counter()
        for line in corpus:
            for word in line.strip().split():
                freq[word] += 1
        return dict(freq)

    def _init_splits(
        self, word_freqs: dict[str, int]
    ) -> dict[str, list[str]]:
        """Инициализирует разбиение каждого слова на символы + маркер конца"""
        splits: dict[str, list[str]] = {}
        for word in word_freqs:
            chars = list(word)
            chars[-1] = chars[-1] + self.END_OF_WORD
            splits[word] = chars
        return splits

    @staticmethod
    def _base_vocab(splits: dict[str, list[str]]) -> dict[str, int]:
        """Собирает начальный словарь из всех уникальных символьных токенов"""
        vocab: dict[str, int] = {}
        for parts in splits.values():
            for part in parts:
                if part not in vocab:
                    vocab[part] = len(vocab)
        return vocab

    @staticmethod
    def _compute_pair_freqs(
        splits: dict[str, list[str]], word_freqs: dict[str, int]
    ) -> dict[tuple[str, str], int]:
        """Считает частоту каждой пары соседних токенов во всех разбиениях"""
        pair_freqs: Counter[tuple[str, str]] = Counter()
        for word, parts in splits.items():
            freq = word_freqs[word]
            for i in range(len(parts) - 1):
                pair_freqs[(parts[i], parts[i + 1])] += freq
        return dict(pair_freqs)

    @staticmethod
    def _merge_pair(
        pair: tuple[str, str], splits: dict[str, list[str]]
    ) -> dict[str, list[str]]:
        """Применяет слияние *pair* ко всем разбиениям"""
        a, b = pair
        merged = a + b
        new_splits: dict[str, list[str]] = {}
        for word, parts in splits.items():
            new_parts: list[str] = []
            i = 0
            while i < len(parts):
                if i < len(parts) - 1 and parts[i] == a and parts[i + 1] == b:
                    new_parts.append(merged)
                    i += 2
                else:
                    new_parts.append(parts[i])
                    i += 1
            new_splits[word] = new_parts
        return new_splits

    def _tokenize_word(self, word: str) -> list[str]:
        """Токенизирует одно слово, применяя сохранённые слияния по порядку"""
        chars = list(word)
        chars[-1] = chars[-1] + self.END_OF_WORD

        for a, b in self._merges:
            merged = a + b
            new_chars: list[str] = []
            i = 0
            while i < len(chars):
                if i < len(chars) - 1 and chars[i] == a and chars[i + 1] == b:
                    new_chars.append(merged)
                    i += 2
                else:
                    new_chars.append(chars[i])
                    i += 1
            chars = new_chars
        return chars


# Задание 1.2. SMILES-токенизатор

class SmilesTokenizer:
    """Regex-based токенизатор для молекулярных формул в формате SMILES"""

    SPECIAL_TOKENS: ClassVar[list[str]] = ["<pad>", "<unk>", "<bos>", "<eos>"]

    # Regex для токенизации SMILES. Порядок альтернатив гарантирует приоритет.
    _SMILES_REGEX = re.compile(
        r"(\[[^\]]+\]|Br|Cl|[A-Za-z0-9@#%=\\/\+\-\.\(\)])"
    )

    def __init__(self) -> None:
        self._token_to_idx: dict[str, int] = {}
        self._idx_to_token: dict[int, str] = {}


    def tokenize(self, smiles: str) -> list[str]:
        """Разбивает SMILES-строку на список токенов согласно правилам"""
        return self._SMILES_REGEX.findall(smiles)

    def fit(self, smiles_list: list[str]) -> None:
        """Строит словарь по корпусу SMILES-строк"""
        tokens = sorted({token for text in smiles_list for token in self.tokenize(text)} - set(self.SPECIAL_TOKENS))
        self._token_to_idx = {token: i for i, token in enumerate(self.SPECIAL_TOKENS + tokens)}
        self._idx_to_token = {i: token for token, i in self._token_to_idx.items()}

    def encode(self, smiles: str, add_special: bool = True) -> list[int]:
        """Кодирует SMILES-строку в список идентификаторов"""
        self._check_fitted()
        ids = [self._token_to_idx.get(token, self._token_to_idx["<unk>"]) for token in self.tokenize(smiles)]
        if add_special:
            ids = [self._token_to_idx["<bos>"]] + ids + [self._token_to_idx["<eos>"]]
        return ids

    def decode(self, token_ids: list[int], skip_special: bool = True) -> str:
        """Декодирует список идентификаторов обратно в SMILES-строку"""
        self._check_fitted()
        tokens = [self._idx_to_token[i] for i in token_ids if i in self._idx_to_token]
        return ''.join(token for token in tokens if not skip_special or token not in self.SPECIAL_TOKENS)

    @property
    def vocab(self) -> dict[str, int]:
        """Возвращает копию словаря ``{токен: id}``"""
        return dict(self._token_to_idx)

    @property
    def vocab_size(self) -> int:
        """Возвращает размер словаря (включая специальные токены)"""
        return len(self._token_to_idx)


    def _check_fitted(self) -> None:
        """Бросает ``RuntimeError``, если словарь не построен"""
        if not self._token_to_idx:
            raise RuntimeError("Tokenizer is not fitted. Call fit() first.")
