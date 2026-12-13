#!/usr/bin/env python3
"""
kokoro_g2p.py — Text-to-Kokoro IPA Phoneme Tokenizer
Uses espeak-ng when installed, with a built-in zero-dependency English lexicon + G2P rule fallback
mapped directly to Kokoro-82M's 114-symbol tokens.txt vocabulary.
"""
from __future__ import annotations

import os
import re
import shutil
import subprocess
from pathlib import Path

# Built-in American English IPA lexicon for common words & technical/voice-assistant terms
_LEXICON: dict[str, str] = {
    "a": "ə", "about": "əbˈaʊt", "above": "əbˈʌv", "across": "əkrˈɔs", "after": "ˈæftɚ",
    "again": "əɡˈɛn", "all": "ˈɔl", "also": "ˈɔlsoʊ", "always": "ˈɔlweɪz", "am": "ˈæm",
    "an": "æn", "and": "ænd", "another": "ənˈʌðɚ", "any": "ˈɛni", "are": "ɑɹ",
    "around": "ɚˈaʊnd", "as": "æz", "ask": "ˈæsk", "at": "æt", "audio": "ˈɔdioʊ",
    "back": "bˈæk", "battery": "bˈætɚi", "be": "bi", "because": "bɪkˈʌz", "been": "bɪn",
    "before": "bɪfˈɔɹ", "best": "bˈɛst", "better": "bˈɛtɚ", "between": "bɪtwˈin", "big": "bˈɪɡ",
    "both": "bˈoʊθ", "build": "bˈɪld", "but": "bʌt", "by": "baɪ",
    "call": "kˈɔl", "can": "kæn", "cannot": "kˈænɑt", "change": "ʧˈeɪnʤ", "check": "ʧˈɛk",
    "clean": "klˈin", "clear": "klˈɪɹ", "close": "klˈoʊz", "code": "kˈoʊd", "come": "kˈʌm",
    "complete": "kəmplˈit", "computer": "kəmpjˈutɚ", "could": "kʊd", "country": "kˈʌntɹi", "cpu": "sˌi pˌi jˈu",
    "current": "kˈɜɹənt", "data": "dˈeɪtə", "day": "dˈeɪ", "default": "dɪfˈɔlt",
    "desktop": "dˈɛsktɑp", "device": "dɪvˈaɪs", "did": "dɪd", "different": "dˈɪfɚənt",
    "do": "du", "does": "dˈʌz", "done": "dˈʌn", "down": "dˈaʊn", "during": "dˈʊɹɪŋ",
    "each": "ˈiʧ", "echo": "ˈɛkoʊ", "eight": "ˈeɪt", "eleven": "ɪlˈɛvən", "else": "ˈɛls",
    "end": "ˈɛnd", "engine": "ˈɛnʤɪn", "enough": "ɪnˈʌf", "error": "ˈɛɹɚ", "even": "ˈivən",
    "every": "ˈɛvɹi", "everything": "ˈɛvɹiθɪŋ", "example": "ɪɡzˈæmpəl",
    "fast": "fˈæst", "faster": "fˈæstɚ", "few": "fjˈu", "file": "fˈaɪl", "files": "fˈaɪlz",
    "find": "fˈaɪnd", "first": "fˈɜst", "five": "fˈaɪv", "for": "fɔɹ", "found": "fˈaʊnd",
    "four": "fˈɔɹ", "frame": "fɹˈeɪm", "free": "fɹˈi", "from": "fɹʌm", "full": "fˈʊl",
    "get": "ɡˈɛt", "give": "ɡˈɪv", "go": "ɡˈoʊ", "good": "ɡˈʊd", "gpu": "ʤˌi pˌi jˈu",
    "great": "ɡɹˈeɪt", "had": "hæd", "has": "hæz", "have": "hæv", "he": "hi",
    "hello": "həlˈoʊ", "help": "hˈɛlp", "her": "hɚ", "here": "hˈɪɹ", "hexagon": "hˈɛksəɡɑn",
    "hey": "hˈeɪ", "hi": "hˈaɪ", "high": "hˈaɪ", "him": "hɪm", "his": "hɪz",
    "home": "hˈoʊm", "hour": "ˈaʊɚ", "how": "hˈaʊ", "hundred": "hˈʌndɹəd",
    "i": "ˈaɪ", "if": "ɪf", "in": "ɪn", "input": "ˈɪnpʊt", "into": "ˈɪntu",
    "is": "ɪz", "it": "ɪt", "its": "ɪts", "just": "ʤˈʌst", "keep": "kˈip",
    "kernel": "kˈɜnəl", "know": "nˈoʊ", "kokoro": "kˌoʊkˈɔɹoʊ",
    "laptop": "lˈæptɑp", "large": "lˈɑɹʤ", "last": "lˈæst", "latency": "lˈeɪtənsi",
    "less": "lˈɛs", "let": "lˈɛt", "like": "lˈaɪk", "line": "lˈaɪn", "linux": "lˈɪnəks",
    "listen": "lˈɪsən", "listening": "lˈɪsənɪŋ", "little": "lˈɪtəl", "live": "lˈaɪv",
    "load": "lˈoʊd", "local": "lˈoʊkəl", "long": "lˈɔŋ", "look": "lˈʊk", "low": "lˈoʊ",
    "machine": "məʃˈin", "made": "mˈeɪd", "make": "mˈeɪk", "many": "mˈɛni", "may": "meɪ",
    "me": "mi", "mean": "mˈin", "memory": "mˈɛmɚi", "message": "mˈɛsɪʤ",
    "microphone": "mˈaɪkɹəfoʊn", "millisecond": "mˈɪləsˌɛkənd", "milliseconds": "mˈɪləsˌɛkəndz",
    "minute": "mˈɪnət", "mode": "mˈoʊd", "model": "mˈɑdəl", "models": "mˈɑdəlz",
    "more": "mˈɔɹ", "morning": "mˈɔɹnɪŋ", "most": "mˈoʊst", "much": "mˈʌʧ", "must": "mʌst",
    "my": "maɪ", "name": "nˈeɪm", "need": "nˈid", "network": "nˈɛtwɜk", "neural": "nˈʊɹəl",
    "never": "nˈɛvɚ", "new": "njˈu", "next": "nˈɛkst", "nice": "nˈaɪs", "nine": "nˈaɪn",
    "no": "nˈoʊ", "not": "nˈɑt", "now": "nˈaʊ", "npu": "ˌɛn pˌi jˈu", "number": "nˈʌmbɚ",
    "of": "ʌv", "off": "ˈɔf", "offline": "ˌɔflˈaɪn", "ok": "oʊkˈeɪ", "okay": "oʊkˈeɪ",
    "omarchy": "oʊmˈɑɹki", "on": "ɑn", "once": "wˈʌns", "one": "wˈʌn", "only": "ˈoʊnli",
    "open": "ˈoʊpən", "or": "ɔɹ", "other": "ˈʌðɚ", "our": "ˈaʊɚ", "out": "ˈaʊt",
    "output": "ˈaʊtpʊt", "over": "ˈoʊvɚ", "own": "ˈoʊn",
    "parakeet": "pˈæɹəkit", "part": "pˈɑɹt", "pass": "pˈæs", "people": "pˈipəl",
    "percent": "pɚsˈɛnt", "place": "plˈeɪs", "play": "plˈeɪ", "please": "plˈiz",
    "point": "pˈɔɪnt", "power": "pˈaʊɚ", "process": "pɹˈɑsɛs", "program": "pɹˈoʊɡɹæm",
    "project": "pɹˈɑʤɛkt", "prompt": "pɹˈɑmpt", "put": "pˈʊt",
    "qualcomm": "kwˈɑlkɑm", "question": "kwˈɛsʧən", "quick": "kwˈɪk", "quickly": "kwˈɪkli",
    "read": "ɹˈid", "ready": "ɹˈɛdi", "real": "ɹˈil", "really": "ɹˈɪli", "right": "ɹˈaɪt",
    "run": "ɹˈʌn", "running": "ɹˈʌnɪŋ", "runtime": "ɹˈʌntaɪm",
    "said": "sˈɛd", "same": "sˈeɪm", "say": "sˈeɪ", "says": "sˈɛz", "screen": "skɹˈin",
    "search": "sˈɜʧ", "second": "sˈɛkənd", "seconds": "sˈɛkəndz", "security": "sɪkjˈʊɹəti",
    "see": "sˈi", "send": "sˈɛnd", "sentinel": "sˈɛntənəl", "server": "sˈɜvɚ",
    "service": "sˈɜvɪs", "set": "sˈɛt", "seven": "sˈɛvən", "she": "ʃi", "should": "ʃʊd",
    "show": "ʃˈoʊ", "simple": "sˈɪmpəl", "six": "sˈɪks", "small": "smˈɔl",
    "snapdragon": "snˈæpdɹæɡən", "so": "sˈoʊ", "some": "sˈʌm", "something": "sˈʌmθɪŋ",
    "sound": "sˈaʊnd", "speak": "spˈik", "speech": "spˈiʧ", "speed": "spˈid",
    "stack": "stˈæk", "start": "stˈɑɹt", "started": "stˈɑɹtɪd", "state": "stˈeɪt",
    "status": "stˈætəs", "still": "stˈɪl", "stop": "stˈɑp", "stream": "stɹˈim",
    "strict": "stɹˈɪkt", "such": "sˈʌʧ", "superwhisper": "sˈupɚwɪspɚ", "sure": "ʃˈʊɹ",
    "synthesis": "sˈɪnθəsɪs", "system": "sˈɪstəm",
    "take": "tˈeɪk", "talk": "tˈɔk", "tell": "tˈɛl", "temperature": "tˈɛmpɹəʧɚ",
    "ten": "tˈɛn", "test": "tˈɛst", "testing": "tˈɛstɪŋ", "text": "tˈɛkst",
    "than": "ðæn", "thank": "θˈæŋk", "thanks": "θˈæŋks", "that": "ðæt", "the": "ðə",
    "their": "ðɛɹ", "them": "ðɛm", "then": "ðɛn", "there": "ðɛɹ", "these": "ðiz",
    "they": "ðeɪ", "thing": "θˈɪŋ", "think": "θˈɪŋk", "this": "ðɪs", "those": "ðoʊz",
    "three": "θɹˈi", "through": "θɹˈu", "time": "tˈaɪm", "to": "tu", "today": "tədˈeɪ",
    "together": "təɡˈɛðɚ", "token": "tˈoʊkən", "tokens": "tˈoʊkənz", "too": "tu",
    "tool": "tˈul", "top": "tˈɑp", "total": "tˈoʊtəl", "transcribe": "tɹænskɹˈaɪb",
    "true": "tɹˈu", "try": "tɹˈaɪ", "turn": "tˈɜn", "two": "tˈu", "type": "tˈaɪp",
    "under": "ˈʌndɚ", "up": "ˈʌp", "us": "ʌs", "use": "jˈuz", "used": "jˈuzd",
    "user": "jˈuzɚ", "using": "jˈuzɪŋ", "very": "vˈɛɹi", "video": "vˈɪdioʊ",
    "voice": "vˈɔɪs", "wait": "wˈeɪt", "want": "wˈɑnt", "warm": "wˈɔɹm", "was": "wʌz",
    "watch": "wˈɑʧ", "watts": "wˈɑts", "way": "wˈeɪ", "we": "wi", "welcome": "wˈɛlkəm",
    "well": "wˈɛl", "were": "wɚ", "what": "wˈʌt", "when": "wˈɛn", "where": "wˈɛɹ",
    "which": "wˈɪʧ", "while": "wˈaɪl", "whisper": "wˈɪspɚ", "who": "hu", "why": "wˈaɪ",
    "will": "wɪl", "window": "wˈɪndoʊ", "with": "wɪð", "without": "wɪðˈaʊt",
    "word": "wˈɜd", "words": "wˈɜdz", "work": "wˈɜk", "working": "wˈɜkɪŋ",
    "world": "wˈɜld", "would": "wʊd", "write": "ɹˈaɪt", "yes": "jˈɛs", "yet": "jˈɛt",
    "you": "ju", "your": "jɔɹ", "zero": "zˈɪɹoʊ",
}

_DIGITS = {
    "0": "zero", "1": "one", "2": "two", "3": "three", "4": "four",
    "5": "five", "6": "six", "7": "seven", "8": "eight", "9": "nine",
}


def load_vocab(tokens_txt: Path) -> dict[str, int]:
    vocab: dict[str, int] = {}
    for line in tokens_txt.read_text(encoding="utf-8").splitlines():
        if not line:
            continue
        # Format: "<symbol> <id>" (note space symbol is "  16")
        idx_sep = line.rfind(" ")
        if idx_sep <= 0:
            continue
        sym = line[:idx_sep]
        tid = int(line[idx_sep + 1 :].strip())
        vocab[sym] = tid
    return vocab


def _rule_word_to_ipa(word: str) -> str:
    """Compact English grapheme-to-IPA fallback for out-of-lexicon words."""
    w = word.lower()
    if w in _LEXICON:
        return _LEXICON[w]
    if w.endswith("s") and len(w) > 3 and w[:-1] in _LEXICON:
        return _LEXICON[w[:-1]] + "z"
    if w.endswith("ed") and len(w) > 4 and w[:-2] in _LEXICON:
        return _LEXICON[w[:-2]] + "d"
    if w.endswith("ing") and len(w) > 5 and w[:-3] in _LEXICON:
        return _LEXICON[w[:-3]] + "ɪŋ"

    out = []
    i = 0
    n = len(w)
    digraphs = [
        ("tion", "ʃən"), ("sion", "ʒən"), ("ough", "oʊ"), ("ight", "aɪt"),
        ("tch", "ʧ"), ("dge", "ʤ"), ("ing", "ɪŋ"), ("ch", "ʧ"), ("sh", "ʃ"),
        ("th", "θ"), ("ph", "f"), ("wh", "w"), ("ck", "k"), ("ng", "ŋ"),
        ("qu", "kw"), ("ee", "i"), ("ea", "i"), ("oo", "u"), ("ou", "aʊ"),
        ("ow", "oʊ"), ("ai", "eɪ"), ("ay", "eɪ"), ("oi", "ɔɪ"), ("oy", "ɔɪ"),
        ("au", "ɔ"), ("aw", "ɔ"), ("er", "ɚ"), ("ir", "ɜɹ"), ("ur", "ɜɹ"),
        ("ar", "ɑɹ"), ("or", "ɔɹ"),
    ]
    singles = {
        "a": "æ", "b": "b", "c": "k", "d": "d", "e": "ɛ", "f": "f", "g": "ɡ",
        "h": "h", "i": "ɪ", "j": "ʤ", "k": "k", "l": "l", "m": "m", "n": "n",
        "o": "ɑ", "p": "p", "q": "k", "r": "ɹ", "s": "s", "t": "t", "u": "ʌ",
        "v": "v", "w": "w", "x": "ks", "y": "i", "z": "z",
    }
    while i < n:
        matched = False
        for pat, rep in digraphs:
            if w.startswith(pat, i):
                out.append(rep)
                i += len(pat)
                matched = True
                break
        if not matched:
            ch = w[i]
            # Silent trailing e
            if ch == "e" and i == n - 1 and n > 2:
                i += 1
                continue
            if ch == "c" and i + 1 < n and w[i + 1] in "eiy":
                out.append("s")
            else:
                out.append(singles.get(ch, ""))
            i += 1
    ipa = "".join(out)
    return ("ˈ" + ipa) if ipa else ""


def text_to_ipa(text: str) -> str:
    """Convert English text to Kokoro IPA string (espeak-ng if present, else built-in G2P)."""
    espeak = os.environ.get("ESPEAK_NG_BIN") or shutil.which("espeak-ng")
    if espeak:
        try:
            res = subprocess.run(
                [espeak, "-v", "en-us", "-q", "--ipa", text],
                capture_output=True, text=True, timeout=5, check=True,
            )
            ipa = " ".join(res.stdout.splitlines()).strip()
            if ipa:
                return ipa
        except Exception:
            pass

    # Normalize digits to words
    norm = re.sub(r"\d", lambda m: f" {_DIGITS[m.group(0)]} ", text)
    parts = re.findall(r"[A-Za-z']+|[.,!?;:]", norm)
    out = []
    for tok in parts:
        if tok in ".,!?;:":
            if out:
                out[-1] = out[-1] + tok
            else:
                out.append(tok)
        else:
            clean = tok.replace("'", "")
            ipa = _rule_word_to_ipa(clean)
            if ipa:
                out.append(ipa)
    return " ".join(out)


def text_to_token_ids(text: str, vocab: dict[str, int], max_len: int = 510) -> tuple[list[int], str]:
    ipa = text_to_ipa(text)
    ids = [vocab[ch] for ch in ipa if ch in vocab]
    ids = ids[:max_len]
    return [0] + ids + [0], ipa
