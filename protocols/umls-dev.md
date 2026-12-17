# Additional concept retrieval on development data

Version 1.0, 14 December 2026 UTC. This is a separate exploratory analysis agreed after the P2 design. Some lexical and image development results were already visible. The following rules precede the first study question linked to a concept. No concept result can enter the primary search, its shortlist, the answer stages, the judge, model selection or the held-out test. Do not edit the P2 lock or its outputs.

## Inputs and question mapping

Use the private UMLS 2026AA English and German index v1 with index.sqlite SHA-256 4f0a540f8583d6da5091bf2ead50b93dd17fcc41bf43891e3e02398d3a6ade5f. Check its edition against the caption database, the figure-lettering manifest and all page identities. Use the complete P2 development query export in its original order, including gaps. Pass only ordinal IDs and unmodified question text to the two model stages. References, labels, family identifiers and page data never enter question linking.

Keep the exact v1 extraction, tokenization, frozen revisions, active-concept decisions and abstention rules. Use a single private finite EU CUDA job for the model calls. First run MedExtractor Liquid with the v1 fields, threshold 0.30, seed 20261214 and BF16. Reuse decisions for known normalized forms, including abstentions. Encode unseen forms with BioELX Retriever in BF16 and retrieve 32 candidates by exhaustive FP32 scoring against the saved normalized FP16 matrix. The numerical worker needs the models and anonymous vectors only. Keep the vocabulary, source database, identifiers and concept resolution on the study host. Verify release after execution. Keep private candidate IDs, scores, decisions, offsets and checksums. Direct links are heuristic. Neither generated captions nor detected concepts constitute evidence.

## Ranking

Start with the union of all confirmed v1 postings. Each distinct non-null query CUI gives at most one vote for each distinct image, independent of how many times or in which sources the concept occurs. For a queried concept appearing on df distinct images, give its matched pages log((N + 1)/(df + 0.5)) points, using the natural logarithm and N equal to all distinct images in the P2 catalogue. Sum in sorted CUI order with math.fsum. Omit unmatched pages. Resolve a repeated placement with the smallest matching page ID and rank by decreasing score, then ascending image digest. An abstention or no match yields an empty ranking. Use no expansion, reranking, score threshold or alternative weighting.

Replay the entire frozen P2 ranking from its stored development artifacts. Check the original top ten and target ranks before comparison. Compare (1) the concept ranking alone and (2) equal reciprocal-rank fusion of the concept ranking and the full frozen ranking against (3) the frozen ranking. Use k=60 and a single vote per image per input ranking. An empty concept ranking leaves the order of the nonempty list intact.

## Reporting

Reuse P2 target definitions and strata, including the graphical assignment heuristic. Report eligibility, CUI and hit coverage, mean per-question recall at 1, 3 and 10, complete coverage at 10 and reciprocal rank. Retain all eligible misses in the denominator. Preserve gap rankings separately. Compare the two supplementary conditions to the same frozen baseline using 10,000 paired family bootstrap draws with seed 20261213. The intervals and differences are descriptive. No tuning, preference rule or clinical claim follows from them.
