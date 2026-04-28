import pytest

from core import pipeline


def test_load_raw_domains_accepts_explicit_override(tmp_path, monkeypatch):
    csv_path = tmp_path / "raw_domains.csv"
    csv_path.write_text(
        "\n".join(
            [
                "domain_name,c1,c2,c3,c4,c5,c6,c7,locator,source_hash",
                "Study A,1,2,3,4,5,6,0.8,AACT-7D-STUDY-A,abc12345",
                "Study B,2,3,4,5,6,7,0.9,AACT-7D-STUDY-B,def67890",
            ]
        ),
        encoding="utf-8",
    )
    monkeypatch.setenv("TDA_RAW_DOMAINS", str(csv_path))

    domains = pipeline.load_raw_domains()

    assert len(domains) == 2
    assert domains[0]["locator"] == "AACT-7D-STUDY-A"
    assert domains[0]["hash"] == "abc12345"
    assert len(domains[0]["coords"]) == 7


def test_load_raw_domains_rejects_missing_provenance_columns(tmp_path, monkeypatch):
    csv_path = tmp_path / "raw_domains.csv"
    csv_path.write_text(
        "\n".join(
            [
                "domain_name,c1,c2,c3,c4,c5,c6,c7,locator",
                "Study A,1,2,3,4,5,6,0.8,AACT-7D-STUDY-A",
            ]
        ),
        encoding="utf-8",
    )
    monkeypatch.setenv("TDA_RAW_DOMAINS", str(csv_path))

    with pytest.raises(ValueError, match="Missing required raw domain columns: source_hash"):
        pipeline.load_raw_domains()


def test_load_raw_domains_rejects_blank_provenance_values(tmp_path, monkeypatch):
    csv_path = tmp_path / "raw_domains.csv"
    csv_path.write_text(
        "\n".join(
            [
                "domain_name,c1,c2,c3,c4,c5,c6,c7,locator,source_hash",
                "Study A,1,2,3,4,5,6,0.8,,abc12345",
            ]
        ),
        encoding="utf-8",
    )
    monkeypatch.setenv("TDA_RAW_DOMAINS", str(csv_path))

    with pytest.raises(ValueError, match="missing locator/source_hash provenance"):
        pipeline.load_raw_domains()
