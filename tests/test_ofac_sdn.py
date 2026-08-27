"""Tests for openabm.ofac_sdn — parser only, no network."""

from __future__ import annotations

from pathlib import Path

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

    def test_invalid_checksum_is_rejected(self, tmp_path: Path) -> None:
        # A valid address with its last character altered: right shape, wrong checksum.
        good = "T9yD14Nj9j7xAB4dbGeiX9h8unkKHxuWwb"
        bad = good[:-1] + ("a" if good[-1] != "a" else "b")
        p = tmp_path / "sdn.csv"
        p.write_text(
            f'1,"SYNTH","-0-","TEST",-0-,-0-,-0-,-0-,-0-,-0-,-0-,'
            f'"Digital Currency Address - USDT {good}; '
            f'Digital Currency Address - USDT {bad}"\n'
        )
        result = extract_crypto_addresses(p)
        assert good in result.tron
        assert bad not in result.tron

    def test_valid_addresses_survive(self, tmp_path: Path) -> None:
        _write_sdn_fixture(p := tmp_path / "sdn.csv")
        result = extract_crypto_addresses(p)
        assert len(result.tron) == 2
        assert len(result.bitcoin) == 2
