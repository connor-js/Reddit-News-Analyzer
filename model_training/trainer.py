import sqlite3
import pandas as pd
import numpy as np
import re
import json
from collections import Counter
from sklearn.model_selection import train_test_split

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
import torch.optim as optim

# Fixed seeds so a retrain gives the same model
torch.manual_seed(42)
np.random.seed(42)

def normalize_sentiment(raw):
    """Map a stored GPT label ('unhappy  ', '5. Unhappy', ...) to happy/neutral/unhappy, or None.

    The stored labels carry trailing spaces and list numbers, so an exact-match lookup
    turned most of them into NaN, which became class 0 ('unhappy') as an integer tensor.
    """
    text = str(raw).lower()
    for label in ('unhappy', 'neutral', 'happy'):
        if re.search(rf'\b{label}\b', text):
            return label
    return None

# 1. Load Data from SQLite Database
# Connect to the SQLite database
conn = sqlite3.connect('reddit_posts.db')

# Read data from the 'training' table
df = pd.read_sql_query("SELECT * FROM training", conn)

# Close the connection
conn.close()

# Normalize labels and drop any that don't parse (before the vocabulary is built)
df['sentiment'] = df['sentiment'].apply(normalize_sentiment)
dropped = df['sentiment'].isna().sum()
df = df.dropna(subset=['sentiment']).reset_index(drop=True)
print(f"Labels: {df['sentiment'].value_counts().to_dict()} ({dropped} unparseable rows dropped)")

# 2. Data Preprocessing

# 2.1 Clean Text Data
def clean_text(text):
    # Lowercase text
    text = text.lower()
    # Remove special characters and numbers
    text = re.sub(r'[^a-z\s]', '', text)
    return text

# Apply the cleaning function to the 'title' and 'comment' columns
df['title'] = df['title'].apply(clean_text)
df['comment'] = df['comment'].apply(clean_text)

# 2.2 Combine Title and Comment
# Concatenate 'title' and 'comment' into a single input text
df['input_text'] = df['title'] + ' ' + df['comment']

# 2.3 Encode Sentiment Labels
label_to_index = {'unhappy': 0, 'neutral': 1, 'happy': 2}
df['label'] = df['sentiment'].map(label_to_index)
assert df['label'].notna().all(), "Unmapped labels would silently become class 0"

# 2.4 Tokenize and Build Vocabulary
# Combine all input texts
all_text = ' '.join(df['input_text'].tolist())

# Split into words
words = all_text.split()

# Build a vocabulary of words and their counts
word_counts = Counter(words)

# Create a mapping from word to index
vocab = sorted(word_counts, key=word_counts.get, reverse=True)
vocab_to_int = {word: idx + 1 for idx, word in enumerate(vocab)}  # Start indexing from 1

# Saves the vocab to int
with open('vocab_to_int.json', 'w') as f:
    json.dump(vocab_to_int, f)

# 2.5 Convert Text to Sequences
def text_to_sequence(text):
    return [vocab_to_int.get(word, 0) for word in text.split()]  # Use 0 if word not in vocab

# Apply the function to convert texts to sequences
df['input_seq'] = df['input_text'].apply(text_to_sequence)

# 2.6 Pad Sequences
def pad_sequences(sequences, seq_length):
    features = np.zeros((len(sequences), seq_length), dtype=int)
    for i, seq in enumerate(sequences):
        seq = seq[:seq_length]  # Truncate sequences longer than seq_length
        features[i, -len(seq):] = np.array(seq)  # Pad sequences shorter than seq_length
    return features

# Set sequence length
sequence_length = 200

# Pad all sequences
features = pad_sequences(df['input_seq'], sequence_length)
labels = df['label'].values

# 3. Prepare Data Loaders

# 3.1 Split Data into Training and Validation Sets
train_x, val_x, train_y, val_y = train_test_split(
    features, labels, test_size=0.2, random_state=42)

# 3.2 Create Custom Dataset
class TextDataset(Dataset):
    def __init__(self, texts, labels):
        self.texts = torch.LongTensor(texts)
        self.labels = torch.LongTensor(labels)
    
    def __len__(self):
        return len(self.texts)
    
    def __getitem__(self, idx):
        return self.texts[idx], self.labels[idx]

# Create dataset instances
train_dataset = TextDataset(train_x, train_y)
val_dataset = TextDataset(val_x, val_y)

# 3.3 Create DataLoaders
batch_size = 64

# Create DataLoader instances
train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)

# 4. Build the Sentiment Analysis Model

# 4.1 Define the Model Architecture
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

# 4.2 Instantiate the Model
# Set hyperparameters
vocab_size = len(vocab_to_int)
embedding_dim = 400
hidden_dim = 256
output_size = 3  # Number of sentiment classes
n_layers = 2

# Instantiate the model
model = SentimentRNN(vocab_size, embedding_dim, hidden_dim, output_size, n_layers)

# 4.3 Define Loss and Optimizer
criterion = nn.NLLLoss()
optimizer = optim.Adam(model.parameters(), lr=0.001)

# 4.4 Check for GPU Availability
train_on_gpu = torch.cuda.is_available()

if train_on_gpu:
    model.cuda()
    print("Training on GPU.")
else:
    print("No GPU available, training on CPU.")

# 5. Train the Model
epochs = 5  # Number of epochs

for epoch in range(epochs):
    # Set the model to training mode
    model.train()
    
    # Variables to monitor training loss and accuracy
    train_losses = []
    train_accuracies = []
    
    for inputs, labels in train_loader:
        # Determine the current batch size
        current_batch_size = inputs.size(0)
        
        # Initialize hidden state with the current batch size
        h = model.init_hidden(current_batch_size)
        
        # Move data and hidden state to GPU if available
        if train_on_gpu:
            inputs, labels = inputs.cuda(), labels.cuda()
            h = tuple([each.cuda() for each in h])
        
        # Detach hidden state to prevent backpropagating through entire history
        h = tuple([each.data for each in h])
        
        # Zero accumulated gradients
        model.zero_grad()
        
        # Forward pass
        outputs, h = model(inputs, h)
        
        # Calculate loss
        loss = criterion(outputs, labels)
        
        # Backward pass and optimization
        loss.backward()
        optimizer.step()
        
        # Calculate accuracy
        _, preds = torch.max(outputs, 1)
        correct = (preds == labels).float()
        accuracy = correct.sum() / len(correct)
        
        # Record loss and accuracy
        train_losses.append(loss.item())
        train_accuracies.append(accuracy.item())
    
    # Evaluate on validation set
    val_h = model.init_hidden(batch_size)
    model.eval()  # Set to evaluation mode
    val_losses = []
    val_accuracies = []
    
    with torch.no_grad():
        for inputs, labels in val_loader:
            # Determine the current batch size for validation
            current_val_batch_size = inputs.size(0)
            val_h = model.init_hidden(current_val_batch_size)
            
            # Move data and hidden state to GPU if available
            if train_on_gpu:
                inputs, labels = inputs.cuda(), labels.cuda()
                val_h = tuple([each.cuda() for each in val_h])
            
            # Forward pass
            outputs, val_h = model(inputs, val_h)
            
            # Calculate loss
            loss = criterion(outputs, labels)
            
            # Calculate accuracy
            _, preds = torch.max(outputs, 1)
            correct = (preds == labels).float()
            accuracy = correct.sum() / len(correct)
            
            # Record loss and accuracy
            val_losses.append(loss.item())
            val_accuracies.append(accuracy.item())
    
    # Print training and validation statistics
    print(f'Epoch {epoch + 1}/{epochs}')
    print(f'Train Loss: {np.mean(train_losses):.4f}, Train Acc: {np.mean(train_accuracies):.4f}')
    print(f'Val Loss: {np.mean(val_losses):.4f}, Val Acc: {np.mean(val_accuracies):.4f}\n')

# 6. Save the Complete Model
# Save the model architecture and parameters
torch.save(model, 'sentiment_rnn_complete_model.pth')
print("Model saved to 'sentiment_rnn_complete_model.pth'.")

# 7. Load the Complete Model (Optional)
# To load the complete model later, you can use:
# model = torch.load('sentiment_rnn_complete_model.pth')
# model.eval()

# 8. Function to Predict Sentiment
def predict_sentiment(model, title, comment):
    model.eval()
    # Clean and preprocess the input sentence
    input_text = clean_text(title) + ' ' + clean_text(comment)
    sequence = text_to_sequence(input_text)
    sequence = pad_sequences([sequence], sequence_length)
    sequence = torch.LongTensor(sequence)
    
    if train_on_gpu:
        sequence = sequence.cuda()
    
    # Initialize hidden state
    h = model.init_hidden(1)
    
    with torch.no_grad():
        output, h = model(sequence, h)
    
    # Get the predicted sentiment
    _, pred = torch.max(output, 1)
    index_to_label = {v: k for k, v in label_to_index.items()}
    return index_to_label[pred.item()]

# Example usage
test_title = "New policy announcement"
test_comment = "I think this is a great step forward!"
predicted_sentiment = predict_sentiment(model, test_title, test_comment)
print(f"Predicted Sentiment: {predicted_sentiment}")
