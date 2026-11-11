Put the parallel corpora here, then describe each file under `corpora.sources` in config.yaml:

* Vashantor (Chittagong, Noakhali, Sylhet, Barishal, Mymensingh; 2,500 pairs each) + its 1,250-pair validation split
* Our standardized parallel corpus (20,635 pairs; Chittagong, Habiganj, Rangpur, Kishoreganj, Tangail)

`python -m src.split` writes R / T / val files to `split/`. Never hand-edit those files.
