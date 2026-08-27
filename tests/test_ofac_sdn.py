"""Tests for openabm.ofac_sdn — parser and fetch guard, no network at all."""

from __future__ import annotations

from pathlib import Path

import pytest

from openabm.ofac_sdn import SdnAddresses, extract_crypto_addresses


def _write_sdn_fixture(path: Path) -> None:
    """Tiny fixture mirroring the loose free-text format of real SDN CSV.

    Real SDN has addresses embedded in 'remarks' / 'akas' free text, not
    in their own column. We reproduce that pattern here.

    Every entity and every address below is SYNTHETIC. Test fixtures for
    an AML product must not attach sanction programs to real entities or
    real third-party addresses — a fabricated designation next to a real
    address is a false public claim.

    The base58 addresses are base58check encodings of fixed all-zero /
    repeated-byte payloads: checksums are VALID (the extractor now rejects
    invalid ones, because emitting an unvalidated regex match published a
    truncated SDN field as a sanctioned address) but they belong to no real
    party.
    """
    # Long lines deliberate — mirrors real SDN format; reflowing them
    # would change the regex-scan target.
    rows = [
        '1,"SYNTHETIC ENTITY ALPHA (TEST FIXTURE)","-0-","TEST",-0-,-0-,-0-,-0-,-0-,-0-,-0-,'
        '"Digital Currency Address - ETH 0xAAAAaaaa0000000000000000000000000000F001;'
        " Digital Currency Address - ETH 0x00000000000000000000000000000000000f0002;"
        ' a.k.a. FIXTURE ALPHA."',
        '2,"SYNTHETIC ENTITY BRAVO (TEST FIXTURE)","-0-","TEST",-0-,-0-,-0-,-0-,-0-,-0-,-0-,'
        '"Digital Currency Address - BTC bc1qtestdatan0trealtestdatan0trealtestq0aa;'
        ' Digital Currency Address - BTC 147Us9aEq2PvBC5wobBJw1yEpQEbPKzssA"',
        '3,"SYNTHETIC ENTITY CHARLIE (TEST FIXTURE)","-0-","TEST",-0-,-0-,-0-,-0-,-0-,-0-,-0-,'
        '"Digital Currency Address - USDT T9yD14Nj9j7xAB4dbGeiX9h8unkKHxuWwb;'
        ' Digital Currency Address - USDT TBXSw8fM4jpQkGc6zZjsVABFpVN7UvXPdV"',
        '4,"TEXT NOISE","-0-","NONE",-0-,-0-,-0-,-0-,-0-,-0-,-0-,'
        '"Lord of the Rings trilogy. THE and a. Just plain English."',
    ]
    path.write_text("\n".join(rows) + "\n")


class TestExtractCryptoAddresses:
    def test_extracts_ethereum_addresses(self, tmp_path: Path) -> None:
        p = tmp_path / "sdn.csv"
        _write_sdn_fixture(p)
        result = extract_crypto_addresses(p)
        assert len(result.ethereum) == 2
        assert "0xaaaaaaaa0000000000000000000000000000f001" in result.ethereum
        # Case normalisation: all lowercased.
        assert all(a == a.lower() for a in result.ethereum)

    def test_extracts_tron_addresses(self, tmp_path: Path) -> None:
        p = tmp_path / "sdn.csv"
        _write_sdn_fixture(p)
        result = extract_crypto_addresses(p)
        assert "T9yD14Nj9j7xAB4dbGeiX9h8unkKHxuWwb" in result.tron
        assert "TBXSw8fM4jpQkGc6zZjsVABFpVN7UvXPdV" in result.tron
        # Tron keeps original base58 case (not normalised).

    def test_extracts_bitcoin_addresses(self, tmp_path: Path) -> None:
        p = tmp_path / "sdn.csv"
        _write_sdn_fixture(p)
        result = extract_crypto_addresses(p)
        assert "bc1qtestdatan0trealtestdatan0trealtestq0aa" in result.bitcoin
        assert "147Us9aEq2PvBC5wobBJw1yEpQEbPKzssA" in result.bitcoin

    def test_filters_plain_english_from_btc_heuristic(self, tmp_path: Path) -> None:
        """`_looks_like_btc` should reject ordinary English words that
        happen to match the legacy BTC regex."""
        p = tmp_path / "sdn.csv"
        _write_sdn_fixture(p)
        result = extract_crypto_addresses(p)
        # Fixture has "Lord of the Rings trilogy" etc. — no real BTC in there.
        assert "LordOfTheRingstrilogyTHEandaJustplainEnglish" not in result.bitcoin

    def test_result_is_frozen(self, tmp_path: Path) -> None:
        p = tmp_path / "sdn.csv"
        _write_sdn_fixture(p)
        result = extract_crypto_addresses(p)
        assert isinstance(result, SdnAddresses)
        # dataclass(frozen=True): field assignment raises.
        try:
            result.ethereum = frozenset()  # type: ignore[misc]
            raise AssertionError("SdnAddresses must be immutable")
        except Exception:
            pass

    def test_empty_file_returns_empty_sets(self, tmp_path: Path) -> None:
        p = tmp_path / "empty.csv"
        p.write_text("")
        result = extract_crypto_addresses(p)
        assert len(result.ethereum) == 0
        assert len(result.tron) == 0
        assert len(result.bitcoin) == 0


class TestChecksumValidation:
    """The extractor previously emitted whatever the regex matched, so a
    truncated SDN field became a 'sanctioned address' while designations whose
    address failed to parse were dropped without a word."""

    def test_invalid_checksum_is_rejected_and_gated(self, tmp_path: Path) -> None:
        # A valid address with its last character altered: right shape, wrong
        # checksum. It must not be served — and because the file DECLARES it,
        # dropping it silently is exactly the shortfall the gate exists for.
        good = "T9yD14Nj9j7xAB4dbGeiX9h8unkKHxuWwb"
        bad = good[:-1] + ("a" if good[-1] != "a" else "b")
        p = tmp_path / "sdn.csv"
        p.write_text(
            f'1,"SYNTH","-0-","TEST",-0-,-0-,-0-,-0-,-0-,-0-,-0-,'
            f'"Digital Currency Address - USDT {good}; '
            f'Digital Currency Address - USDT {bad}"\n'
        )
        with pytest.raises(RuntimeError) as exc:
            extract_crypto_addresses(p)
        assert bad in str(exc.value)

        # Acknowledging the defective token explicitly lets the rest serve —
        # the bad address still must not appear in the result.
        result = extract_crypto_addresses(p, allow_unrecovered={bad})
        assert good in result.tron
        assert bad not in result.tron

    def test_valid_addresses_survive(self, tmp_path: Path) -> None:
        _write_sdn_fixture(p := tmp_path / "sdn.csv")
        result = extract_crypto_addresses(p)
        assert len(result.tron) == 2
        assert len(result.bitcoin) == 2


class TestReconciliationGate:
    """SDN.CSV truncates long remarks mid-address; SDN_COMMENTS.CSV carries
    the continuation. Measured live 2026-08-27: 8 designation addresses were
    truncated fragments, all recoverable by the join. Extraction must either
    recover every declared covered-format address or refuse to serve."""

    _FULL_TRON = "T9yD14Nj9j7xAB4dbGeiX9h8unkKHxuWwb"

    def _write_truncated(self, tmp_path: Path) -> tuple[Path, Path]:
        cut = 12  # SDN export cuts the remark mid-token
        head, tail = self._FULL_TRON[:cut], self._FULL_TRON[cut:]
        sdn = tmp_path / "sdn.csv"
        sdn.write_text(
            f'7,"SYNTH TRUNCATED","-0-","TEST",-0-,-0-,-0-,-0-,-0-,-0-,-0-,'
            f'"a.k.a. FIXTURE; Digital Currency Address - USDT {head}"\n'
        )
        comments = tmp_path / "sdn_comments.csv"
        comments.write_text(f'7,"{tail}; a.k.a. FIXTURE TAIL."\n')
        return sdn, comments

    def test_truncated_address_recovered_via_comments_join(self, tmp_path: Path) -> None:
        sdn, comments = self._write_truncated(tmp_path)
        result = extract_crypto_addresses(sdn, comments)
        assert self._FULL_TRON in result.tron

    def test_truncated_address_without_comments_raises(self, tmp_path: Path) -> None:
        sdn, _ = self._write_truncated(tmp_path)
        with pytest.raises(RuntimeError) as exc:
            extract_crypto_addresses(sdn)
        # The message names the fragment so the operator sees WHAT was lost.
        assert self._FULL_TRON[:12] in str(exc.value)

    def test_uncovered_currency_is_counted_not_failed(self, tmp_path: Path) -> None:
        """XMR/LTC/... designations are outside this parser's screening scope
        by design — they must not trip the gate."""
        p = tmp_path / "sdn.csv"
        p.write_text(
            '8,"SYNTH XMR","-0-","TEST",-0-,-0-,-0-,-0-,-0-,-0-,-0-,'
            '"Digital Currency Address - XMR 4synthetictestmonerofixturevalue"\n'
        )
        result = extract_crypto_addresses(p)  # must not raise
        assert len(result.ethereum | result.tron | result.bitcoin) == 0

    def test_gate_names_every_missing_token(self, tmp_path: Path) -> None:
        """Two independent losses must BOTH be named — a partial error
        message hides the second missed designation behind the first."""
        p = tmp_path / "sdn.csv"
        p.write_text(
            '9,"SYNTH MULTI","-0-","TEST",-0-,-0-,-0-,-0-,-0-,-0-,-0-,'
            '"Digital Currency Address - XBT 1TruncFrag; '
            'Digital Currency Address - ETH 0xdeadbeef"\n'
        )
        with pytest.raises(RuntimeError) as exc:
            extract_crypto_addresses(p)
        assert "1TruncFrag" in str(exc.value)
        assert "0xdeadbeef" in str(exc.value)


class TestFetchTruncationGuard:
    """A cut transfer must never be cached as the sanctions list. A truncated
    body is SELF-CONSISTENT for the reconciliation gate (declared markers only
    exist in the bytes that survived), so the fetch layer is the only place
    the cut is visible. Measured live 2026-08-27: `read(amount)` against a
    Content-Length response returns short WITHOUT raising when the transfer
    is cut — which is exactly how an earlier revision of the size cap
    silently cached partial lists. These tests drive the guard through a
    fake response reproducing that clamping behaviour (no sockets)."""

    class _FakeResponse:
        """Mimics http.client: read(n) serves from a buffer and returns b''
        at exhaustion — NO error when fewer bytes arrived than declared."""

        def __init__(self, body: bytes, declared: int | None) -> None:
            self._buf = body
            self.length = declared

        def read(self, n: int = -1) -> bytes:
            if n is None or n < 0:
                out, self._buf = self._buf, b""
                return out
            out, self._buf = self._buf[:n], self._buf[n:]
            return out

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

    def _patch(self, monkeypatch: pytest.MonkeyPatch, body: bytes, declared: int | None):
        import urllib.request

        monkeypatch.setattr(
            urllib.request, "urlopen",
            lambda *a, **k: self._FakeResponse(body, declared),
        )

    def test_truncated_transfer_raises_and_caches_nothing(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from openabm.ofac_sdn import fetch_sdn_csv

        self._patch(monkeypatch, b"x" * 400, declared=1000)
        cache = tmp_path / "sdn.csv"
        with pytest.raises(RuntimeError, match="truncated"):
            fetch_sdn_csv(cache_path=cache)
        assert not cache.exists(), "a truncated download must not be cached"

    def test_oversized_declared_length_refused_before_reading(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        import openabm.ofac_sdn as mod

        self._patch(monkeypatch, b"", declared=mod._MAX_DOWNLOAD_BYTES + 1)
        cache = tmp_path / "sdn.csv"
        with pytest.raises(RuntimeError, match="ceiling"):
            mod.fetch_sdn_csv(cache_path=cache)
        assert not cache.exists()

    def test_unknown_length_stream_over_cap_refused(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Chunked/unknown-length responses carry no Content-Length to check
        up front; the accumulating cap must stop them instead."""
        import openabm.ofac_sdn as mod

        self._patch(monkeypatch, b"x" * (mod._MAX_DOWNLOAD_BYTES + 2), declared=None)
        cache = tmp_path / "sdn.csv"
        with pytest.raises(RuntimeError, match="refusing to buffer"):
            mod.fetch_sdn_csv(cache_path=cache)
        assert not cache.exists()

    def test_complete_transfer_is_cached(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from openabm.ofac_sdn import fetch_sdn_csv

        body = b"synthetic,csv,content\n"
        self._patch(monkeypatch, body, declared=len(body))
        cache = tmp_path / "sdn.csv"
        out = fetch_sdn_csv(cache_path=cache)
        assert out == cache
        assert cache.read_bytes() == body
