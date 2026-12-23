# Preparing authorized inputs

Request access to the DrugBank XML export through DrugBank under the terms applicable to your institution. The reference XML reports version 5.1 and export date 2025-01-02. Obtain the exact benchmark files and label dictionaries from their providers or the study authors under the relevant agreements. A new split, a newer XML export or a reconstructed negative set may change the results. No benchmark records or pretrained weights are bundled.

Use one folder per dataset under `data/`. In each folder create `splits/S0`, `splits/S1` and `splits/S2`. Keep source ordering, duplicates and directions. Do not renumber labels.

- For Ryu-DDI use `ryu_ddi`. Every split needs `drug_smiles.csv` with drug_id and smiles, and train.csv, valid.csv and original_test.csv with smiles_A, smiles_B and integer label (0–85). Match SMILES exactly against that split's map.
- For DrugBank-2025 use `drugbank2025`. Supply the same files, with drug_id_A and drug_id_B in the pair files and label 0–196. Retain the benchmark node2id.json for provenance. The loader uses the supplied IDs.
- For either multiclass benchmark, an already corrected test.csv is sufficient for inference. Preparation filters original_test.csv in place order by the count of endpoints in the train drug set (2, 1 or 0). If both files exist it checks their agreement. Keep the original validation split.
- For TWOSIDES use `twosides`. Supply id2drug.json keyed by string ID with smiles and optional db, plus the frozen relation2id.json and used_relation_subset.json. Each train_ddi.txt, valid_ddi.txt and test_ddi.txt is headerless TSV with two IDs, a comma-separated 200-bit supervision mask in the supplied subset order and a binary flag. Preserve the provided negative records. A flag applies only to supervised columns. The loader consumes the frozen column order directly.

## From XML to vectors

Run from the source root with all three mappings in place. The XML reader uses the two S1 drug_smiles.csv registries and TWOSIDES id2drug.json. Use a fresh working data directory for each rebuild.

```bash
python -m parse_ddi.profiles /path/to/authorized.xml --data-root data
python -m parse_ddi.prepare ryu_ddi S0 --data-root data
python -m parse_ddi.prepare drugbank2025 S0 --data-root data
python -m parse_ddi.prepare twosides S0 --data-root data
```

Repeat the last three commands for S1 and S2. Alternatively provide authorized semantic_profiles.json in each dataset folder, keyed by ID with text and semantic_available, plus semantic_available.json for TWOSIDES. Use an empty string for absent text. The XML parser uses single-drug fields, filters interaction language and identifiers, removes aliases and caps lists at 20, text fields at 1,000 characters and profiles at 8,000. Structure matches resolve IDs only. See `parse_ddi/profiles.py` for field order and ambiguity checks.

Each fit uses sorted training IDs including empty documents for multiclass and only available training profiles for TWOSIDES. The word unigram/bigram vocabulary has at most 20,000 entries. Fit IDF and randomized SVD on the same rows (seed 33). Transform all profiles with these fixed estimators and L2-normalize. TWOSIDES S1 and S2 have 252 fitted coordinates and four trailing zeros. Missing inputs are 256 zeros before projection. Each split stores tfidf.pkl, svd.pkl and semantic_embeddings.pkl locally. Keep these private. Only load trusted pickle files and checkpoints.

Coverage uses the union of S0 train, validation and original test endpoints. Ryu-DDI has 1,701/1,706, DrugBank-2025 has 2,146/2,146 and TWOSIDES has 342/604. The DrugBank registry includes one additional unused ID. Test counts for S0/S1/S2 are 38,319/32,269/1,901, 122,149/134,753/17,973 and 16,506/13,398/710 respectively.
