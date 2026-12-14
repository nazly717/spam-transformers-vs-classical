# Raw data (not committed)

Put two files here:

1. `SMSSpamCollection` — UCI SMS Spam Collection (Almeida et al., 2011).
   Download: https://archive.ics.uci.edu/dataset/228/sms+spam+collection → unzip → take the file `SMSSpamCollection`.
2. `enron_spam.csv` — Enron-Spam emails (Metsis et al., 2006) as a CSV with a `text` column and a `label` (ham/spam) or `label_num` (0/1) column.
   Example source: Kaggle "Spam Mails Dataset" (`spam_ham_dataset.csv`, 5,171 emails) → rename to `enron_spam.csv`.

Raw data is ignored by git; `src/data.py` deduplicates and splits it with fixed seeds.
