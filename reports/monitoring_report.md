# Evaluation monitoring report

- Agent: `ap_invoice`
- Updated: 2026-12-25
- Mode: offline_mocked (Offline graph run (mocked LLM; latency/cost N/A, not production) - ap_invoice)
- Cases executed: 25
- Overall: 60/60 checks (100.0%)

| Dimension | Result | Coverage / details |
|---|---:|---|
| Status / outcome accuracy | 100.0% | 9/9 checks |
| Recall@3 | 100.0% | 6/6 RAG cases |
| RBAC leak rate | 0.0% | 0 leaks / 8 security cases (target: 0%) |
| Citation grounding | 100.0% | 25/25 cases |
| Tool sequence accuracy | 100.0% | 12/12 nodes |
| Latency | p50 N/A ms; p95 N/A ms | 0 cases (mocked LLM: not measured, not production latency/cost) |
| Average cost | N/A USD | 0 cases (mocked LLM: not measured, not production latency/cost) |
