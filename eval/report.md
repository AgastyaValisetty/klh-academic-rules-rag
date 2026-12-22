# RAG Evaluation Report — KLH Academic Rules Assistant

- **Mode:** `Full End-to-End (Retrieval + OpenRouter LLM)`
- **In-Scope Retrieval Hit@K (Printed Page):** 100.0% (13/13)
- **Citation Page Accuracy:** 100.0% (13/13)
- **Key Fact Coverage:** 100.0% (13/13)
- **Verified Grounding Check Pass Rate:** 100.0%
- **Out-of-Scope Abstention Rate:** 100.0% (5/5)

| ID | Category | Expected p. | Retrieved p. | Gate | Top Score | Status | Cited p. |
|---|---|---|---|---|---|---|---|
| Q1 | handout | [12, 13] | [12, 13, 14, 17, 19, 28] | True | 0.488 | answered | [12, 28] |
| Q2 | handout | [12] | [12, 13, 28] | True | 0.266 | answered | [12, 13, 28] |
| Q3 | handout | [13, 14] | [12, 13, 14, 28] | True | 0.219 | answered | [13] |
| Q4 | handout | [16] | [16, 17, 18, 19, 23] | True | 0.308 | answered | [16] |
| Q5 | handout | [11, 18] | [11, 13, 14, 17, 18, 28] | True | 0.256 | answered | [11, 18] |
| Q6 | handout | [17] | [5, 13, 17, 19, 24, 25, 28] | True | 0.245 | answered | [17] |
| Q7 | handout | [6, 7] | [6, 7, 27, 28, 29] | True | 0.247 | answered | [6, 7] |
| Q8 | handout | [5] | [5, 10, 19, 24, 28] | True | 0.200 | answered | [5] |
| Q9 | handout | [21, 22] | [13, 21, 22, 28] | True | 0.220 | answered | [21, 22] |
| Q10 | handout | [10, 11] | [6, 10, 11, 15, 23, 28, 29] | True | 0.281 | answered | [10, 11, 28] |
| U1 | unseen | [28] | [4, 16, 18, 28, 29] | True | 0.518 | answered | [28] |
| U2 | unseen | [13] | [13, 15, 23, 28] | True | 0.251 | answered | [13] |
| U3 | unseen | [27] | [6, 13, 23, 27, 28] | True | 0.220 | answered | [13, 27, 28] |
| OOS1 | out_of_scope | [] | [5, 9, 10, 11, 18, 19] | False | 0.180 | not_found | [] |
| OOS2 | out_of_scope | [] | [13, 22, 23, 28] | False | 0.102 | not_found | [] |
| OOS3 | out_of_scope | [] | [8, 13, 17, 21, 22, 23] | True | 0.157 | not_found | [] |
| OOS4 | out_of_scope | [] | [23, 26, 28] | False | 0.208 | not_found | [] |
| OOS5 | out_of_scope | [] | [13, 19, 21, 28] | False | 0.272 | not_found | [] |
