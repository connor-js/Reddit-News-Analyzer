# tester.py

import sqlite3
import pandas as pd
import numpy as np
import re
import json
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader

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

def normalize_sentiment(raw):
    """
    Maps a stored GPT label ('unhappy  ', '5. Unhappy', ...) to happy/neutral/unhappy, or None.
    An exact-match lookup turned most stored labels into NaN, which became class 0 ('unhappy').
    """
    text = str(raw).lower()
    for label in ('unhappy', 'neutral', 'happy'):
        if re.search(rf'\b{label}\b', text):
            return label
    return None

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
    Custom Dataset for loading text and labels.
    """
    def __init__(self, texts, labels):
        self.texts = torch.LongTensor(texts)
        self.labels = torch.LongTensor(labels)
    
    def __len__(self):
        return len(self.texts)
    
    def __getitem__(self, idx):
        return self.texts[idx], self.labels[idx]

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
# 4. Main Testing Function
# =========================

def main():
    # -------------------------
    # a. Load Mappings
    # -------------------------
    # Load vocabulary
    with open('vocab_to_int.json', 'r') as f:
        vocab_to_int = json.load(f)
    print("Vocabulary loaded from 'vocab_to_int.json'.")
    
    # Load label mapping
    with open('label_to_index.json', 'r') as f:
        label_to_index = json.load(f)
    print("Label mapping loaded from 'label_to_index.json'.")
    
    # Create index_to_label mapping
    index_to_label = {int(v): k for k, v in label_to_index.items()}
    
    # -------------------------
    # b. Load Testing Data from SQLite
    # -------------------------
    # Connect to the SQLite database
    conn = sqlite3.connect('reddit_posts.db')
    
    # Read data from the 'testing' table
    df_test = pd.read_sql_query("SELECT * FROM testing", conn)
    
    # Close the connection
    conn.close()
    print("Testing data loaded from 'testing' table.")
    
    # -------------------------
    # c. Preprocess Testing Data
    # -------------------------
    # Clean text data
    df_test['title'] = df_test['title'].apply(clean_text)
    df_test['comment'] = df_test['comment'].apply(clean_text)
    
    # Combine title and comment
    df_test['input_text'] = df_test['title'] + ' ' + df_test['comment']
    
    # Encode sentiment labels (normalize first; drop any that don't parse)
    df_test['sentiment'] = df_test['sentiment'].apply(normalize_sentiment)
    dropped = df_test['sentiment'].isna().sum()
    df_test = df_test.dropna(subset=['sentiment']).reset_index(drop=True)
    print(f"Test labels: {df_test['sentiment'].value_counts().to_dict()} ({dropped} unparseable rows dropped)")
    df_test['label'] = df_test['sentiment'].map(label_to_index)
    assert df_test['label'].notna().all(), "Unmapped labels would silently become class 0"
    
    # Convert text to sequences
    df_test['input_seq'] = df_test['input_text'].apply(lambda x: text_to_sequence(x, vocab_to_int))
    
    # Pad sequences
    sequence_length = 200
    test_features = pad_sequences(df_test['input_seq'], sequence_length)
    test_labels = df_test['label'].values
    
    print("Testing data preprocessed.")
    
    # -------------------------
    # d. Create Dataset and DataLoader
    # -------------------------
    test_dataset = TextDataset(test_features, test_labels)
    test_loader = DataLoader(test_dataset, batch_size=64, shuffle=False)
    print("Test DataLoader created.")
    
    # -------------------------
    # e. Load the Trained Model
    # -------------------------
    # Set hyperparameters (ensure they match the training configuration)
    vocab_size = len(vocab_to_int)
    embedding_dim = 400
    hidden_dim = 256
    output_size = 3  # Number of sentiment classes
    n_layers = 2
    
    # Instantiate the model
    model = SentimentRNN(vocab_size, embedding_dim, hidden_dim, output_size, n_layers)
    
    # Load the saved model state
    # The file is a whole pickled model saved by trainer.py; PyTorch 2.6+ needs weights_only=False to load it
    model.load_state_dict(torch.load('sentiment_rnn_complete_model.pth', map_location=torch.device('cpu'), weights_only=False).state_dict())
    print("Trained model loaded from 'sentiment_rnn_complete_model.pth'.")
    
    # Set the model to evaluation mode
    model.eval()
    
    # -------------------------
    # f. Device Configuration
    # -------------------------
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    print(f"Model moved to {device}.")

    # -------------------------
    # g. Initialize Variables for Accuracy Calculation
    # -------------------------
    total = 0
    correct = 0
    all_preds, all_labels = [], []

    # -------------------------
    # h. Disable Gradient Calculation
    # -------------------------
    with torch.no_grad():
        # Initialize hidden state (optional, since we're not training)
        for inputs, labels in test_loader:
            batch_size = inputs.size(0)
            hidden = model.init_hidden(batch_size)
            hidden = tuple([each.to(device) for each in hidden])
            
            # Move inputs and labels to device
            inputs, labels = inputs.to(device), labels.to(device)
            
            # Forward pass
            outputs, hidden = model(inputs, hidden)
            
            # Get predictions
            _, preds = torch.max(outputs, 1)
            
            # Update total and correct predictions
            total += labels.size(0)
            correct += (preds == labels).sum().item()
            all_preds.extend(preds.cpu().tolist())
            all_labels.extend(labels.cpu().tolist())

    # -------------------------
    # i. Calculate and Print Accuracy, Baseline, F1 and Confusion Matrix
    # -------------------------
    accuracy = (correct / total) * 100
    print(f"\nTest Accuracy: {accuracy:.2f}%")

    # Accuracy alone hid a model that predicted one class for everything, so compare it with
    # always guessing the most common class, and report per-class and macro F1.
    from sklearn.metrics import classification_report, confusion_matrix
    names = [k for k, _ in sorted(label_to_index.items(), key=lambda kv: kv[1])]
    majority = pd.Series(all_labels).value_counts(normalize=True).iloc[0] * 100
    print(f"Majority-class baseline: {majority:.2f}%")
    print(classification_report(all_labels, all_preds, labels=list(range(len(names))),
                                target_names=names, digits=3, zero_division=0))
    print("Confusion matrix (rows = true, columns = predicted):")
    print(pd.DataFrame(confusion_matrix(all_labels, all_preds, labels=list(range(len(names)))),
                       index=names, columns=names))

if __name__ == "__main__":
    main()
