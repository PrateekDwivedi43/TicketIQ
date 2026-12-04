# Data attribution

The models and search indexes here were built from, and the indexes contain text of:

| Data | Source | License |
|---|---|---|
| Customer support tickets (synthetic) | https://huggingface.co/datasets/Tobi-Bueck/customer-support-tickets | CC BY-NC 4.0: non-commercial use only |
| Apache Cassandra, Hadoop, HBase and Spark issues | https://github.com/av9ash/gitbugs | CC BY 4.0 |

Changes made: text cleaned, email addresses (and issue keys in Apache issues) replaced by
placeholders, duplicates and unsuitable rows removed, and data split for evaluation.

`nltk_data` holds the VADER sentiment lexicon (Hutto and Gilbert), distributed with NLTK.

Do not use this deployment commercially.
