import pandas as pd

# Load datasets
fake_df = pd.read_csv('Datasets/Fake.csv')
true_df = pd.read_csv('Datasets/True.csv')

# Add labels
fake_df['label'] = 0  # Fake news
true_df['label'] = 1  # True news

# Combine datasets
news_df = pd.concat([fake_df, true_df], ignore_index=True)

# Show basic info
print('Dataset shape:', news_df.shape)
print('Label counts:')
print(news_df['label'].value_counts())
print('Sample data:')
print(news_df[['title', 'text', 'label']].head())
