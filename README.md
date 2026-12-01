# FinResearch_RAG

**Learning retrieval and agent control for evidence-grounded financial question answering.**

FinResearch_RAG is a research-oriented financial agent built with LangChain. Rather than relying on a larger language model, it investigates how domain-adapted retrieval and lightweight, learned agent policies can improve the quality and efficiency of financial research while keeping the reasoning LLM fixed.

The project combines a trainable hybrid RAG system, an adaptive retrieval controller, and a supervised next-action policy with tool-based numerical reasoning and evidence verification. Data preparation, training, evaluation, and inference are implemented in a single reproducible notebook.

## Research objectives

- **Financial retrieval:** adapt the embedding model and reranker to financial evidence, especially difficult negatives from the same document.
- **Harness learning:** learn when more evidence is needed and which action the agent should take, rather than relying exclusively on fixed retrieval budgets and prompts.
- **Grounded numerical reasoning:** delegate arithmetic to a restricted calculator and retain traceable evidence and tool outputs.
- **Controlled evaluation:** isolate the contributions of retrieval training, static configuration optimization, and learned policies using held-out financial questions.

## Architecture

```mermaid
flowchart TD
    Q[Financial question] --> A[LangChain agent]
    A <--> L[Frozen tool-capable LLM]
    A <--> P[Learned next-action policy]
    A --> R[Financial retrieval tool]
    R --> H[BM25 + dense retrieval]
    H --> K[Fine-tuned cross-encoder reranker]
    K --> C[Learned evidence-coverage controller]
    C -->|Insufficient evidence| E[Expand retrieval budget]
    C -->|Sufficient evidence| S[Evidence with source IDs]
    E --> S
    S --> A
    A <--> T[Restricted calculator and source verification]
    A --> O[Answer, citations, calculations and execution trace]
```

The language model is the reasoning engine; the harness controls its access to evidence and tools. Both API-based and local chat-model interfaces are provided. The CPU-oriented research workflow does not update the reasoning LLM's weights.

## Methodology

### 1. Domain-adapted retrieval

Financial questions frequently require exact numerical evidence rather than merely semantically similar text. FinResearch combines BM25, normalized dense embeddings, weighted reciprocal rank fusion, and cross-encoder reranking.

The bi-encoder is initialized from `BAAI/bge-small-en-v1.5` and fine-tuned with cosine-distance triplet loss:

$$
\mathcal L_{\mathrm{triplet}} = \max\{0, d(q,d^+) - d(q,d^-) + m\}.
$$

Positive chunks come from annotated evidence; hard negatives are mined from BM25 rankings within the same financial document. The cross-encoder (`cross-encoder/ms-marco-MiniLM-L-6-v2`) is trained on relevant and non-relevant query–chunk pairs. Validation experiments isolate embedding and reranker adaptation.

### 2. Learned retrieval-budget controller

A logistic regression model estimates the probability that the initial top-$k$ contains all required evidence:

$$
\hat p_\psi(y=1\mid x)=\sigma(w^\top x+b).
$$

Features include query coverage, retrieval scores and score gaps, query length, and context size. If the estimated probability is below a threshold, the harness expands the returned context from $k$ to $K$.

Fusion weights, initial and expanded budgets, and the decision threshold are selected on validation data using a coverage–cost objective:

$$
J(\phi)=\operatorname{CompleteEvidenceRecall}(\phi)-\lambda\,\mathbb E[N_{\mathrm{chunks}}].
$$

The number of returned chunks is a proxy for context cost, not a direct measure of latency or API expenditure. The controller needs no LLM calls during training.

### 3. Learned action policy

A separate multinomial logistic regression model learns a six-action policy from annotated and simulated decision states:

$$
\pi_\psi(a\mid s)=\operatorname{softmax}(Ws+b)_a.
$$

| Action | Purpose |
| --- | --- |
| `search` | Retrieve financial evidence |
| `refine` | Reformulate the retrieval query |
| `calculate` | Execute a numerical operation |
| `verify` | Check an evidence source |
| `answer` | Produce the final answer |
| `abstain` | Avoid an unsupported answer |

LangChain middleware injects the policy recommendation and, when confidence is sufficiently high, restricts the available tools. Otherwise, the LLM retains access to the full tool set. The model still generates tool arguments and the final answer.

This is supervised policy learning over observable state features, not end-to-end reinforcement learning. Gold evidence is used to construct training labels but is not supplied to the deployed policy.

### 4. Evidence-grounded reasoning

The agent exposes three core tools: `search_filings`, `calculate`, and `verify_evidence`. The result records citations, source excerpts, calculations, tool calls, policy decisions, verification diagnostics, latency, and available token usage.

The notebook also provides optional claim-level natural language inference (NLI) and numerical operand provenance checks. These are diagnostic safeguards, not formal proofs of financial correctness.

## Data and evaluation

[FinQA](https://github.com/czyssrs/FinQA) is the main supervised dataset, providing financial questions, numerical answers, calculation programs, and supporting evidence. The notebook removes cross-split report/document overlaps, reserves training report groups for fitting the harness separately from retriever training, and selects configuration parameters on validation data.

Additional ingestion paths support [DocFinQA](https://huggingface.co/datasets/kensho/DocFinQA) for long-document experiments and [SEC EDGAR](https://www.sec.gov/search-filings/edgar-search-assistance/accessing-edgar-data) for selected public filings. The primary FinQA benchmark is **document-scoped**: the target document is supplied to retrieval. It should not be interpreted as unrestricted company-level search. DocFinQA overlaps with FinQA and is not an independent generalization benchmark.

### Retrieval and harness ablations

| Variant | What changes |
| --- | --- |
| BM25 | Sparse retrieval baseline |
| Pretrained dense retrieval | Semantic retrieval baseline |
| Pretrained hybrid retrieval | Sparse + dense fusion |
| Hybrid + pretrained reranker | Cross-encoder reranking |
| Trained embedding / reranker | Domain adaptation (separate validation ablations) |
| Both trained | Combined retrieval training |
| Static optimized retrieval | Validation-selected fusion and budget |
| Learned controller | Query-dependent evidence budget |

Retrieval metrics include evidence Recall, complete-evidence recall, MRR, NDCG, average returned chunks, and context length. The action policy is evaluated separately on validation decision states using classification metrics. With a fixed external LLM, end-to-end comparisons can additionally measure numerical accuracy, citation precision and recall, grounded accuracy, abstention, tool calls, and latency.

**Experiment status:** Training and evaluation code is implemented; no final benchmark numbers or performance gains are asserted here. Run the notebook to generate results. The CPU workflow evaluates retrieval and supervised harness components; actual end-to-end LLM evaluation requires a model connection. Action classification accuracy alone does not establish improved agent task success.

## Getting started

### CPU / laptop workflow

1. Open `FinResearch.ipynb` in Jupyter. Run the dependency installation cell and restart the kernel if required. Internet access is needed for datasets and pretrained weights.
2. Run the shared implementation and smoke-test cells in order. In the original notebook, the LangChain smoke test depends on fixtures created by the preceding core smoke test.
3. Set the experiment flags in the configuration cell:

```python
PROFILE = 'pilot'
RUN_LOCAL_LLM = False
RUN_SFT = False
RUN_GRPO = False
RUN_DOCFINQA = False
RUN_EDGAR = False
RUN_SEMANTIC = False
RUN_API_BASELINE = False
```

4. Run Sections 1–4b to prepare FinQA, fit the retrieval models, and train the two harness policies. No API key or CUDA GPU is needed for these stages. Transformer encoder training and reranking can still be slow on CPU; start with the pilot profile (up to 600/100/40 train/validation/test questions), and reduce the sample caps or encoder batch sizes if necessary.
5. Run Section 6 with local LLM training disabled to initialize the evaluation variables, then run the retrieval-only evaluation cell in Section 8. This produces the held-out retrieval comparison without LLM calls. The SFT and GRPO stages are not required for this workflow.

### Use the agent with an external LLM

After Sections 1–4b, the `FinancialAgent` class and trained models are available directly in the notebook. The following example uses an OpenAI-compatible LangChain chat model through `ChatOpenAI` (an API key and provider access are required; API usage may incur charges).

```python
from getpass import getpass
import os
from langchain_openai import ChatOpenAI

if not os.getenv('OPENAI_API_KEY'):
    os.environ['OPENAI_API_KEY'] = getpass('OpenAI API key: ')

llm = ChatOpenAI(model=API_MODEL, temperature=0)

agent = FinancialAgent(
    llm=llm,
    retriever=trained_retriever,
    config=policy_cfg,
    action_policy=action_policy,
)

sample = splits['test'][0]
result = agent.run(sample['question'], document_id=sample['document_id'])

print(result.answer)
print(result.sources)
print(result.calculations)
print(result.policy_trace)
print(result.verification)
result.export_json(RESULTS / 'sample_research.json')
```

The notebook's built-in `RUN_API_BASELINE` branch evaluates an external model with the optimized retrieval controller. To isolate the next-action policy as well, run the following after Section 6, using the same API model and held-out examples:

```python
api_rows = []
for name, cfg in [
    ('API_static', static_cfg),
    ('API_adaptive', optimized_cfg),
    ('API_action_policy', policy_cfg),
]:
    api_rows.extend(evaluate_agent(
        name, llm, trained_retriever, cfg, 'agent', test_examples
    ))
display(summarize_agent(api_rows))
```

For arbitrary company questions, build the selected EDGAR corpus first (`RUN_EDGAR = True` with a valid `SEC_USER_AGENT`), then construct the agent with `data_path=DATA/'edgar_corpus.jsonl'`, `checkpoint_path=CKPT`, `config=policy_cfg`, and `trained=True`. Unlike the scoped FinQA example, omit `document_id`. Coverage depends on the filings actually downloaded.

## Repository structure

```text
FinResearch/
├── FinResearch.ipynb       # Self-contained implementation and experiments
├── README.md
├── data/                  # Generated locally
├── checkpoints/           # Generated locally
└── results/               # Generated locally
```

Generated artifacts include trained encoder weights, `controller.joblib`, `action_policy.joblib`, `static_config.json`, `harness_config.json`, `policy_config.json`, validation search grids, and `retrieval_test.csv`. Keep generated data, weights, API credentials, and caches out of version control. The notebook includes its own dependency installation cell.

## Scope and limitations

- The current focus is domain-adapted retrieval and learning the external agent harness with a fixed reasoning LLM. Optional QLoRA SFT and GRPO-style code remains in the notebook as an extension; those LLM weight updates are not part of the CPU workflow and have not been established by completed training results.
- The action policy is trained on oracle-labeled and partially simulated states; its generalization to real interactive trajectories needs separate end-to-end validation. Confidence gating does not guarantee that the LLM will obey a recommendation or stop correctly.
- Retrieval training and evaluation rely on mapped FinQA annotations. Full-report parsing, cross-company retrieval, reporting periods, and units require further validation. No live market-data or investment recommendation system is claimed.
- Arithmetic, citation and optional NLI checks are imperfect. A supported source ID or a correct numerical answer does not by itself establish the validity of a financial conclusion.

## References

- Chen et al., [FinQA: A Dataset of Numerical Reasoning over Financial Data](https://aclanthology.org/2021.emnlp-main.300/), EMNLP 2021.
- [DocFinQA: A Long-Context Financial Reasoning Dataset](https://arxiv.org/abs/2401.06915).
- Cormack et al., [Reciprocal Rank Fusion Outperforms Condorcet and Individual Rank Learning Methods](https://doi.org/10.1145/1571941.1572114), SIGIR 2009.
- [Sentence Transformers](https://www.sbert.net/) · [LangChain](https://docs.langchain.com/) · [SEC EDGAR](https://www.sec.gov/search-filings).
