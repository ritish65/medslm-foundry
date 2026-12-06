"""Source ingestion adapters.

Local JSONL/text ingestion is fully deterministic and is used by tests. Public API
connectors are included for reproducible corpus construction but are deliberately
rate-limited and record provenance metadata.
"""

from __future__ import annotations

import time
from datetime import date
from pathlib import Path
from typing import Any
from urllib.parse import urlencode

import httpx
from defusedxml import ElementTree as ET
from pydantic import HttpUrl

from medslm_foundry.core.errors import DatasetError
from medslm_foundry.core.utils import read_jsonl, stable_id
from medslm_foundry.schemas.datasets import DatasetSourceConfig, SourceDocument


def load_jsonl_source(config: DatasetSourceConfig) -> list[SourceDocument]:
    if config.path is None:
        raise DatasetError(f"source {config.name} requires a path")
    documents: list[SourceDocument] = []
    for index, row in enumerate(read_jsonl(config.path)):
        text = row.get("text") or row.get("abstract") or row.get("content")
        if not isinstance(text, str) or not text.strip():
            continue
        document_id = str(row.get("id") or row.get("document_id") or stable_id(config.name, index, text[:80]))
        documents.append(
            SourceDocument(
                id=document_id,
                source=config.source_name or config.name,
                text=text,
                title=row.get("title") if isinstance(row.get("title"), str) else None,
                url=row.get("url") if isinstance(row.get("url"), str) else None,
                license=str(row.get("license") or config.license_name),
                retrieval_date=date.today(),
                publication_date=row.get("publication_date")
                if isinstance(row.get("publication_date"), date)
                else None,
                synthetic=bool(row.get("synthetic", config.synthetic)),
                metadata={
                    key: value
                    for key, value in row.items()
                    if key not in {"id", "text", "abstract", "content"}
                },
            )
        )
        if len(documents) >= config.max_records:
            break
    return documents


def load_text_directory(config: DatasetSourceConfig) -> list[SourceDocument]:
    if config.path is None:
        raise DatasetError(f"source {config.name} requires a path")
    root = Path(config.path)
    if not root.is_dir():
        raise DatasetError(f"text directory does not exist: {root}")
    documents: list[SourceDocument] = []
    paths = sorted(path for path in root.rglob("*") if path.suffix.lower() in {".txt", ".md"})
    for path in paths[: config.max_records]:
        text = path.read_text(encoding="utf-8", errors="replace")
        relative = path.relative_to(root).as_posix()
        documents.append(
            SourceDocument(
                id=stable_id(config.name, relative),
                source=config.source_name or config.name,
                text=text,
                title=path.stem,
                license=config.license_name,
                retrieval_date=date.today(),
                synthetic=config.synthetic,
                metadata={"path": relative},
            )
        )
    return documents


class RetryingHttpClient:
    def __init__(self, timeout: float = 30.0, retries: int = 3, rate_limit_seconds: float = 0.4) -> None:
        self.timeout = timeout
        self.retries = retries
        self.rate_limit_seconds = rate_limit_seconds
        self._last_request = 0.0

    def get(self, url: str, *, params: dict[str, Any] | None = None) -> httpx.Response:
        delay = max(0.0, self.rate_limit_seconds - (time.monotonic() - self._last_request))
        if delay:
            time.sleep(delay)
        last_error: Exception | None = None
        for attempt in range(self.retries):
            try:
                self._last_request = time.monotonic()
                response = httpx.get(url, params=params, timeout=self.timeout, follow_redirects=True)
                if response.status_code in {429, 500, 502, 503, 504} and attempt < self.retries - 1:
                    retry_after = float(response.headers.get("retry-after", 2**attempt))
                    time.sleep(min(retry_after, 30.0))
                    continue
                response.raise_for_status()
                return response
            except (httpx.HTTPError, ValueError) as exc:
                last_error = exc
                if attempt < self.retries - 1:
                    time.sleep(min(2**attempt, 30.0))
        raise DatasetError(f"HTTP ingestion failed for {url}: {last_error}")


class PubMedIngestor:
    """Small NCBI E-utilities ingestion adapter.

    NCBI usage policies require rate limiting and recommend an API key/email for
    higher-volume use. This connector defaults to conservative limits.
    """

    base_url = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils"

    def __init__(self, client: RetryingHttpClient | None = None, api_key: str | None = None) -> None:
        self.client = client or RetryingHttpClient(rate_limit_seconds=0.4)
        self.api_key = api_key

    def fetch(self, config: DatasetSourceConfig) -> list[SourceDocument]:
        if not config.query:
            raise DatasetError("pubmed source requires a query")
        params: dict[str, Any] = {
            "db": "pubmed",
            "term": config.query,
            "retmode": "json",
            "retmax": min(config.max_records, 200),
        }
        if self.api_key:
            params["api_key"] = self.api_key
        search = self.client.get(f"{self.base_url}/esearch.fcgi", params=params).json()
        ids = search.get("esearchresult", {}).get("idlist", [])
        if not ids:
            return []
        fetch_params: dict[str, Any] = {"db": "pubmed", "id": ",".join(ids), "retmode": "xml"}
        if self.api_key:
            fetch_params["api_key"] = self.api_key
        xml_text = self.client.get(f"{self.base_url}/efetch.fcgi", params=fetch_params).text
        return self._parse_pubmed_xml(xml_text, config)

    @staticmethod
    def _parse_pubmed_xml(xml_text: str, config: DatasetSourceConfig) -> list[SourceDocument]:
        root = ET.fromstring(xml_text)
        documents: list[SourceDocument] = []
        for article in root.findall(".//PubmedArticle"):
            pmid = article.findtext(".//PMID") or stable_id(ET.tostring(article, encoding="unicode")[:500])
            title_element = article.find(".//ArticleTitle")
            title = "".join(title_element.itertext()) if title_element is not None else None
            abstract_parts = []
            for abstract_text in article.findall(".//Abstract/AbstractText"):
                label = abstract_text.attrib.get("Label")
                content = "".join(abstract_text.itertext()).strip()
                if content:
                    abstract_parts.append(f"{label}: {content}" if label else content)
            text = "\n".join(abstract_parts)
            if not text:
                continue
            documents.append(
                SourceDocument(
                    id=str(pmid),
                    source=config.source_name or "pubmed",
                    title=title,
                    text=text,
                    url=HttpUrl(f"https://pubmed.ncbi.nlm.nih.gov/{pmid}/"),
                    license=config.license_name or "NLM PubMed terms",
                    retrieval_date=date.today(),
                    metadata={"query": config.query},
                )
            )
        return documents


class ClinicalTrialsIngestor:
    """ClinicalTrials.gov v2 public-data ingestion adapter."""

    base_url = "https://clinicaltrials.gov/api/v2/studies"

    def __init__(self, client: RetryingHttpClient | None = None) -> None:
        self.client = client or RetryingHttpClient(rate_limit_seconds=0.5)

    def fetch(self, config: DatasetSourceConfig) -> list[SourceDocument]:
        params = {
            "query.term": config.query or "",
            "pageSize": min(config.max_records, 100),
            "format": "json",
        }
        payload = self.client.get(f"{self.base_url}?{urlencode(params)}").json()
        documents: list[SourceDocument] = []
        for study in payload.get("studies", [])[: config.max_records]:
            protocol = study.get("protocolSection", {})
            identification = protocol.get("identificationModule", {})
            description = protocol.get("descriptionModule", {})
            eligibility = protocol.get("eligibilityModule", {})
            nct_id = identification.get("nctId") or stable_id(str(study)[:500])
            parts = [
                identification.get("briefTitle", ""),
                description.get("briefSummary", ""),
                "Eligibility criteria:\n" + eligibility.get("eligibilityCriteria", ""),
                f"Minimum age: {eligibility.get('minimumAge', 'not stated')}",
                f"Maximum age: {eligibility.get('maximumAge', 'not stated')}",
                f"Sex: {eligibility.get('sex', 'not stated')}",
            ]
            text = "\n\n".join(part for part in parts if part and part.strip())
            if not text:
                continue
            documents.append(
                SourceDocument(
                    id=nct_id,
                    source=config.source_name or "clinical_trials",
                    title=identification.get("briefTitle"),
                    text=text,
                    url=HttpUrl(f"https://clinicaltrials.gov/study/{nct_id}"),
                    license=config.license_name or "ClinicalTrials.gov public data",
                    retrieval_date=date.today(),
                    metadata={"query": config.query, "eligibility": eligibility},
                )
            )
        return documents


def ingest_source(config: DatasetSourceConfig) -> list[SourceDocument]:
    if config.type == "jsonl":
        return load_jsonl_source(config)
    if config.type == "text_directory":
        return load_text_directory(config)
    if config.type == "pubmed":
        return PubMedIngestor().fetch(config)
    if config.type == "clinical_trials":
        return ClinicalTrialsIngestor().fetch(config)
    raise DatasetError(f"unsupported source type: {config.type}")
