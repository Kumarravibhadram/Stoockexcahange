# Stock Market Learning RAG Knowledge Base

This package contains 10 original educational documents focused on the Indian stock market.

## Files
- Documents SMK-001 through SMK-005: PDF
- Documents SMK-006 through SMK-010: DOCX
- `metadata_manifest.json`: one metadata record per document
- `metadata_manifest.jsonl`: JSON Lines metadata, convenient for ingestion pipelines

## Suggested ingestion workflow
1. Load PDF and DOCX files with format-specific document loaders.
2. Preserve the document ID, title, category, tags, language, region, version, and source type as metadata.
3. Split on headings and paragraphs first; then use a recursive character or token splitter.
4. Test multiple chunk sizes and overlaps rather than assuming one setting is optimal. A starting experiment is 500, 700, and 1,000 tokens with 10–15% overlap.
5. Store `section` as chunk-level metadata. Keep `document_id` stable across all chunks from the same source.
6. Embed chunks and upsert them into your vector database.
7. Evaluate retrieval using questions with known supporting sections. Measure recall@k, precision@k, MRR or nDCG, and answer faithfulness.
8. Keep a source citation or document ID in every retrieved chunk so generated answers can cite their evidence.

## Metadata fields
`document_id`, `title`, `file_name`, `file_type`, `category`, `tags`, `summary`, `language`, `region`, `version`, `character_count`, `source_type`, `created_for`, and `suggested_chunking`.

## Important
The material is educational and is not personalised investment, legal, or tax advice. Market products involve risk. Rules, fees, tax treatment, settlement arrangements, and product details may change. Verify current information using official sources such as SEBI, NSE, BSE, NSDL, CDSL, the Income Tax Department, and official issuer documents.
