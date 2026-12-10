import os
import praw
import sqlite3
import pandas as pd
import numpy as np
import re
import json
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
import os
from tqdm import tqdm
import warnings

# Suppress specific warnings if necessary
warnings.filterwarnings("ignore", category=FutureWarning)

# =========================
# 1. Define Preprocessing Functions
# =========================

def clean_text(text):
    """
    Cleans the input text by lowercasing and removing non-alphabetic characters.
    """
    text = text.lower()
    text = re.sub(r'[^a-z\s]', '', text)
    return text

def text_to_sequence(text, vocab_to_int):
    """
    Converts cleaned text into a sequence of integers based on the vocabulary.
    Unknown words are mapped to 0.
    """
    return [vocab_to_int.get(word, 0) for word in text.split()]

def pad_sequences(sequences, seq_length=200):
    """
    Pads or truncates sequences to a fixed length.
    """
    features = np.zeros((len(sequences), seq_length), dtype=int)
    for i, seq in enumerate(sequences):
        seq = seq[:seq_length]  # Truncate sequences longer than seq_length
        features[i, -len(seq):] = np.array(seq)  # Pad sequences shorter than seq_length
    return features

# =========================
# 2. Define Custom Dataset
# =========================

class TextDataset(Dataset):
    """
    Custom Dataset for loading text.
    """
    def __init__(self, texts):
        self.texts = torch.LongTensor(texts)
    
    def __len__(self):
        return len(self.texts)
    
    def __getitem__(self, idx):
        return self.texts[idx]

# =========================
# 3. Define the SentimentRNN Model
# =========================

class SentimentRNN(nn.Module):
    def __init__(self, vocab_size, embedding_dim, hidden_dim, output_size, n_layers=2):
        super(SentimentRNN, self).__init__()
        
        self.hidden_dim = hidden_dim
        self.n_layers = n_layers
        
        # Embedding layer
        self.embedding = nn.Embedding(vocab_size + 1, embedding_dim, padding_idx=0)
        
        # LSTM layer
        self.lstm = nn.LSTM(embedding_dim, hidden_dim, n_layers, 
                            batch_first=True, dropout=0.5)
        
        # Fully connected layer
        self.fc = nn.Linear(hidden_dim, output_size)
        
        # Activation function
        self.softmax = nn.LogSoftmax(dim=1)
    
    def forward(self, x, hidden):
        # Pass the input through the embedding layer
        embeds = self.embedding(x)
        
        # Pass the embeddings through the LSTM layer
        lstm_out, hidden = self.lstm(embeds, hidden)
        
        # Take the output from the last time step
        lstm_out = lstm_out[:, -1, :]
        
        # Pass through the fully connected layer
        out = self.fc(lstm_out)
        
        # Apply softmax activation
        out = self.softmax(out)
        
        return out, hidden
    
    def init_hidden(self, batch_size):
        # Initialize hidden state
        weight = next(self.parameters()).data
        hidden = (weight.new(self.n_layers, batch_size, self.hidden_dim).zero_(),
                  weight.new(self.n_layers, batch_size, self.hidden_dim).zero_())
        return hidden

# =========================
# 4. Define Sentiment Analysis Function
# =========================

def analyze_sentiment(model, dataloader, device):
    """
    Analyzes sentiment for all comments in the dataloader using the provided model.
    
    Returns:
    - List of predicted sentiment indices.
    """
    model.eval()
    sentiments = []
    
    with torch.no_grad():
        for inputs in tqdm(dataloader, desc="Analyzing Sentiments"):
            batch_size = inputs.size(0)
            hidden = model.init_hidden(batch_size)
            hidden = tuple([each.to(device) for each in hidden])
            
            inputs = inputs.to(device)
            
            outputs, hidden = model(inputs, hidden)
            _, preds = torch.max(outputs, 1)
            sentiments.extend(preds.cpu().numpy())
    
    return sentiments

# =========================
# 5. Main Function
# =========================

def main():
    # -------------------------
    # a. Load Mappings
    # -------------------------
    # Load vocabulary
    vocab_path = 'vocab_to_int.json'
    if not os.path.exists(vocab_path):
        print(f"Vocabulary file '{vocab_path}' not found.")
        return
    with open(vocab_path, 'r') as f:
        vocab_to_int = json.load(f)
    print("Vocabulary loaded.")
    
    # Load label mapping
    label_mapping_path = 'label_to_index.json'
    if not os.path.exists(label_mapping_path):
        print(f"Label mapping file '{label_mapping_path}' not found.")
        return
    with open(label_mapping_path, 'r') as f:
        label_to_index = json.load(f)
    print("Label mapping loaded.")
    
    # Create index_to_label mapping
    index_to_label = {int(v): k for k, v in label_to_index.items()}
    
    # -------------------------
    # b. Initialize Reddit Instance
    # -------------------------
    # Fetch credentials from environment variables or replace with your credentials
    REDDIT_CLIENT_ID = os.getenv('REDDIT_CLIENT_ID')
    REDDIT_CLIENT_SECRET = os.getenv('REDDIT_CLIENT_SECRET')
    REDDIT_USER_AGENT = 'storyCollectorV1/0.1 by Tall-Kaleidoscope455'
    
    reddit = praw.Reddit(
        client_id=REDDIT_CLIENT_ID,
        client_secret=REDDIT_CLIENT_SECRET,
        user_agent=REDDIT_USER_AGENT
    )
    
    # -------------------------
    # c. Fetch Top Post and Comments
    # -------------------------
    subreddit = reddit.subreddit('news')
    try:
        top_post = next(subreddit.top(time_filter='day', limit=1))
    except StopIteration:
        print("No posts found in r/news for the current day.")
        return
    
    print(f"Top post title: {top_post.title}")
    
    # Replace MoreComments to fetch all first-level comments
    top_post.comments.replace_more(limit=0)
    first_level_comments = [
        comment.body for comment in top_post.comments
        if isinstance(comment, praw.models.Comment)
    ][:500]  # Limit to 500 comments
    
    if not first_level_comments:
        print("No comments found for the top post.")
        return
    
    print(f"Fetched {len(first_level_comments)} first-level comments.")
    
    # -------------------------
    # d. Preprocess Comments
    # -------------------------
    df_comments = pd.DataFrame({'comment': first_level_comments})
    df_comments['clean_comment'] = df_comments['comment'].apply(clean_text)
    df_comments['input_seq'] = df_comments['clean_comment'].apply(lambda x: text_to_sequence(x, vocab_to_int))
    sequence_length = 200
    test_features = pad_sequences(df_comments['input_seq'], sequence_length)
    
    print("Preprocessing completed.")
    
    # -------------------------
    # e. Create Dataset and DataLoader
    # -------------------------
    test_dataset = TextDataset(test_features)
    test_loader = DataLoader(test_dataset, batch_size=64, shuffle=False)
    
    print("DataLoader created.")
    
    # -------------------------
    # f. Load the Trained Model
    # -------------------------
    model_path = 'sentiment_rnn_complete_model.pth'
    if not os.path.exists(model_path):
        print(f"Model file '{model_path}' not found.")
        return
    
    # Set hyperparameters (ensure they match the training configuration)
    vocab_size = len(vocab_to_int)
    embedding_dim = 400
    hidden_dim = 256
    output_size = 3  # Number of sentiment classes
    n_layers = 2
    
    # Initialize the model architecture
    model = SentimentRNN(vocab_size, embedding_dim, hidden_dim, output_size, n_layers)
    
    # Load the entire model directly
    # Updated to handle the loading correctly
    try:
        model = torch.load(model_path, map_location=torch.device('cpu'), weights_only=False)  # whole pickled model; PyTorch 2.6+ needs weights_only=False
        print("Trained model loaded successfully.")
    except Exception as e:
        print(f"Error loading the model: {e}")
        return
    
    # -------------------------
    # g. Device Configuration
    # -------------------------
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    print(f"Model is using device: {device}")
    
    # -------------------------
    # h. Analyze Sentiments
    # -------------------------
    sentiments_indices = analyze_sentiment(model, test_loader, device)
    
    # Convert sentiment indices to labels
    sentiments_labels = [index_to_label.get(idx, 'unknown') for idx in sentiments_indices]
    
    # -------------------------
    # i. Aggregate Results
    # -------------------------
    total_comments = len(sentiments_labels)
    happy_count = sentiments_labels.count('happy')
    neutral_count = sentiments_labels.count('neutral')
    unhappy_count = sentiments_labels.count('unhappy')
    unknown_count = sentiments_labels.count('unknown')
    
    happy_percent = (happy_count / total_comments) * 100
    neutral_percent = (neutral_count / total_comments) * 100
    unhappy_percent = (unhappy_count / total_comments) * 100
    unknown_percent = (unknown_count / total_comments) * 100
    
    # -------------------------
    # j. Output Results
    # -------------------------
    print("\n===== Sentiment Analysis Results =====")
    print(f"Total Comments Analyzed: {total_comments}\n")
    print(f"Happy: {happy_count} ({happy_percent:.2f}%)")
    print(f"Neutral: {neutral_count} ({neutral_percent:.2f}%)")
    print(f"Unhappy: {unhappy_count} ({unhappy_percent:.2f}%)")
    if unknown_count > 0:
        print(f"Unknown: {unknown_count} ({unknown_percent:.2f}%)")
    print("======================================\n")
    
    # Optional: Save results to a CSV file
    output_df = pd.DataFrame({
        'comment': df_comments['comment'],
        'sentiment': sentiments_labels
    })
    output_df.to_csv('sentiment_analysis_results.csv', index=False)
    print("Detailed results saved to 'sentiment_analysis_results.csv'.")

if __name__ == "__main__":
    main()
