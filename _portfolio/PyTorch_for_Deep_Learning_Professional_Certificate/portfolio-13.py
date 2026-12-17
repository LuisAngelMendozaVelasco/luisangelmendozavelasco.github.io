# ---
# jupyter:
#   jupytext:
#     formats: ipynb,py:percent
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
#       jupytext_version: 1.19.7
#   kernelspec:
#     display_name: PTfDL
#     language: python
#     name: python3
# ---

# %% [markdown]
# # Translation System

# %% [markdown]
# <a target="_blank" href="https://colab.research.google.com/github/LuisAngelMendozaVelasco/luisangelmendozavelasco.github.io/blob/master/_portfolio/PyTorch_for_Deep_Learning_Professional_Certificate/portfolio-13.ipynb"><img src="https://www.tensorflow.org/images/colab_logo_32px.png">Run in Google Colab</a>

# %% [markdown]
# **Objective**: Build a complete Encoder-Decoder architecture for neural machine translation.

# %% [markdown]
# The [encoder-decoder architecture](https://arxiv.org/pdf/2110.15253) is the foundation of many sequence-to-sequence (seq2seq) tasks, particularly machine translation. This architecture allows us to transform an input sequence (like an English sentence) into an output sequence (like a Spanish translation) by learning the complex mappings between languages.
#
# The encoder-decoder architecture is a powerful framework for sequence-to-sequence learning tasks. It consists of two main components working in tandem:
#
# - **The Encoder**: Processes the entire input sequence and creates a rich representation (context) of it.
# - **The Decoder**: Takes this context and generates the output sequence step by step.
#
# Think of it as a two-stage translation process:
#
# - First, the encoder "understands" the source sentence completely.
# - Then, the decoder "expresses" this understanding in the target language.
#
# The encoder-decoder architecture follows these key principles:
#
# 1. **Encoding Phase**: The encoder processes the entire input sequence (e.g., an English sentence) and produces a sequence of hidden states that capture the meaning and context of each word in relation to the entire sentence.
# 2. **Context Passing**: The encoder's output (hidden states) is passed to the decoder as context. In transformer models, this happens through cross-attention mechanisms.
# 3. **Decoding Phase**: The decoder generates the output sequence one token at a time, using:
#     - The encoder's context (through cross-attention)
#     - Previously generated tokens (through self-attention)
#     - Learned patterns from training data
# 4. **Autoregressive Generation**: During inference, the decoder generates tokens sequentially, where each new token depends on all previously generated tokens.
#
# The information flow in an encoder-decoder transformer can be visualized as:
#
# ![information flow](https://github.com/LuisAngelMendozaVelasco/PyTorch_for_Deep_Learning_Professional_Certificate/raw/07599b4ebd7789fe0af96be6a8b5f3e7b6baa5f7/PyTorch-Advanced_Architectures_and_Deployment/Week3/Labs/Assignment/images/encoder_decoder_architecture.svg)
#
# Each component plays a crucial role:
#
# - **Encoder Self-Attention**: Helps each word understand its context within the source sentence.
# - **Decoder Self-Attention**: Ensures coherence in the generated target sequence.
# - **Cross-Attention**: Connects source and target, allowing the decoder to "look at" relevant parts of the input when generating each output word.

# %% [markdown]
# ## Import libraries

# %%
import random
import re
from collections import Counter
from torch.utils.data import Dataset, DataLoader, random_split
import torch
from torch import nn, optim
from torchinfo import summary
from datetime import datetime
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
sns.set_style("whitegrid")

# %% [markdown]
# ## Load the dataset

# %% [markdown]
# We will work with a set of English-Spanish sentence pairs.

# %% language="bash"
#
# wget -nc --progress=bar:force:noscroll "http://www.manythings.org/anki/spa-eng.zip" -P "/tmp/spa-eng"
# unzip -qn "/tmp/spa-eng/spa-eng.zip" -d "/tmp/spa-eng"

# %% [markdown]
# Load the translation pairs as list of tuples and display some random examples.

# %%
dataset_file = "/tmp/spa-eng/spa.txt"
translation_pairs = []  # This will be a list of tuples

with open(dataset_file, 'r', encoding='utf-8') as f:
    lines = f.readlines()

    for line in lines:
        parts = line.strip().split('\t')

        if len(parts) >= 2:
            # Creating tuple (English, Spanish)
            translation_pairs.append((parts[0], parts[1]))

print(f"=== Random sample English-Spanish pairs ===")
random_pairs = random.sample(translation_pairs, k=5)

for eng, spa in random_pairs:
    print(f"English: {eng}")
    print(f"Spanish: {spa}")
    print("-" * 50)


# %% [markdown]
# Before training a translation model, the text data needs to be properly preprocessed. This involves two key steps:
#
# - **Text Normalization**: Converting text to lowercase, handling special characters, and preserving language-specific features (like accents in French or umlauts in German).
# - **Tokenization**: Splitting sentences into individual tokens (words and punctuation) while preserving contractions like "he's" or "can't".

# %%
class MultilingualTokenizer:
    """
    Tokenizer that can handle multiple languages
    """
    def __init__(self, language='French'):
        self.language = language
    
    def __call__(self, text):
        # Convert to lowercase
        text = text.lower()
        
        # Language-specific handling
        if self.language == 'Russian':
            # Keep Cyrillic characters
            text = re.sub(r"([.!?])", r" \1", text)
            tokens = re.findall(r"[\w]+|[.!?]", text)
        else:
            # Improved handling for Latin-based languages
            # First, add spaces around punctuation (but not apostrophes within words)
            text = re.sub(r"([.!?])", r" \1", text)
            # Find words (including contractions) and punctuation
            # This pattern captures:
            # - Words with internal apostrophes (contractions)
            # - Regular words
            # - Punctuation marks
            tokens = re.findall(r"\b\w+(?:'\w+)*\b|[.!?]", text)
        
        return tokens

def normalize_string(s, language='French'):
    """
    Normalize a string based on the target language
    """
    # Convert to lowercase
    s = s.lower().strip()
    
    # Language-specific normalization
    if language == 'Russian':
        # Keep Cyrillic characters
        s = re.sub(r"([.!?])", r" \1", s)
        s = re.sub(r"[^а-яА-Яa-zA-Z.!?]+", r" ", s)
    elif language in ['French', 'Spanish', 'Portuguese', 'Italian']:
        # Keep Latin characters with accents and apostrophes for contractions
        s = re.sub(r"([.!?])", r" \1", s)
        s = re.sub(r"[^a-zA-ZÀ-ÿ'.!?]+", r" ", s)  # Added apostrophe
    elif language == 'German':
        # Keep German special characters and apostrophes
        s = re.sub(r"([.!?])", r" \1", s)
        s = re.sub(r"[^a-zA-ZÄäÖöÜüß'.!?]+", r" ", s)  # Added apostrophe
    else:
        # Default handling (including English) - keep apostrophes for contractions
        s = re.sub(r"([.!?])", r" \1", s)
        s = re.sub(r"[^a-zA-Z'.!?]+", r" ", s)  # Added apostrophe
    
    # Remove extra spaces
    s = re.sub(r"\s+", r" ", s).strip()
    
    return s


# %%
# Apply normalization to all pairs
normalized_pairs = []
max_pairs = min(150000, len(translation_pairs)) # Process first 150,000 pairs for faster training
max_length = 40 # Keep sentences with <= 40 words

for eng, spa in translation_pairs[:max_pairs]:
    eng_norm = normalize_string(eng, 'English')
    spa_norm = normalize_string(spa, "Spanish")
    
    # Filter by length for more manageable training
    if len(eng_norm.split()) <= max_length and len(spa_norm.split()) <= max_length:
        normalized_pairs.append((eng_norm, spa_norm))

# Create tokenizer for the selected language
tokenizer = MultilingualTokenizer("Spanish")

# Test the tokenizer with examples containing contractions
print(f"=== Tokenizer Test ===")

# Test with English contractions
test_sentences = [
    "Hello, how are you?",
    "He's going to the store.",
    "I can't believe it's working!",
    "They're here, aren't they?"
]

for test_sentence in test_sentences:
    tokens = tokenizer(test_sentence)
    print(f"Original: {test_sentence}")
    print(f"Tokenized: {tokens}")
    print("-" * 50)


# %% [markdown]
# Now we'll build vocabularies for both English and Spanish languages.

# %%
def build_vocab(sentences, tokenizer, min_freq=1):
    """
    Build vocabulary from sentences
    """
    counter = Counter()  # Counter to count word frequencies in all sentences
    
    for sent in sentences:
        counter.update(tokenizer(sent))  # Tokenize sentence and add token counts
    
    # Start vocab with special tokens for translation
    # <pad>: padding token, <unk>: unknown token, <sos>: start of sequence, <eos>: end of sequence
    vocab = ['<pad>', '<unk>', '<sos>', '<eos>'] + [w for w, c in counter.items() if c >= min_freq]
    
    # Create a mapping from word to unique index
    word2idx = {w: i for i, w in enumerate(vocab)}
    # Create a mapping from index back to word (inverse of word2idx)
    idx2word = {i: w for i, w in enumerate(vocab)}
    
    # Return the vocab list and the two dictionaries
    return vocab, word2idx, idx2word


# %%
# Extract English and Spanish language sentences separately
eng_sentences, spa_sentences = zip(*normalized_pairs)

# Build vocabularies for both languages
print("=== Building English vocabulary ===")
eng_vocab, eng_word2idx, eng_idx2word = build_vocab(eng_sentences, tokenizer, min_freq=2)
print(f"English vocab size: {len(eng_vocab)}")
print(f"First 20 English vocab words: {eng_vocab[:20]}")

print(f"\n=== Building Spanish vocabulary ===")
spa_vocab, spa_word2idx, spa_idx2word = build_vocab(spa_sentences, tokenizer, min_freq=2)
print(f"Spanish vocab size: {len(spa_vocab)}")
print(f"First 20 Spanish vocab words: {spa_vocab[:20]}")


# %% [markdown]
# For the encoder-decoder model, we need to prepare pairs of sequences where each source sentence is paired with its target translation. We'll add special tokens to mark the beginning and end of sequences.

# %%
def prepare_sequence(sentence, tokenizer, word2idx, max_length=20, add_special_tokens=True):
    """
    Convert a sentence to a list of indices with special tokens
    """
    tokens = tokenizer(sentence)
    
    if add_special_tokens:
        # Add <sos> at the beginning and <eos> at the end
        tokens = ['<sos>'] + tokens + ['<eos>']
    
    # Convert tokens to indices
    indices = [word2idx.get(token, word2idx['<unk>']) for token in tokens]
    
    # Pad or truncate to max_length
    if len(indices) < max_length:
        # Pad with <pad> tokens
        indices = indices + [word2idx['<pad>']] * (max_length - len(indices))
    else:
        # Truncate if too long
        indices = indices[:max_length]
    
    return indices


# %%
# Prepare all translation pairs
prepared_pairs = []

for eng, spa in normalized_pairs:
    # Prepare source (English) - no special tokens for encoder input
    eng_tokens = tokenizer(eng)
    eng_indices = [eng_word2idx.get(token, eng_word2idx['<unk>']) for token in eng_tokens]
    
    # Pad or truncate
    if len(eng_indices) < max_length:
        eng_indices = eng_indices + [eng_word2idx['<pad>']] * (max_length - len(eng_indices))
    else:
        eng_indices = eng_indices[:max_length]
    
    # Prepare spanish - with special tokens for decoder
    spa_indices = prepare_sequence(spa, tokenizer, spa_word2idx, max_length, add_special_tokens=True)
    prepared_pairs.append((eng_indices, spa_indices))

# Show an example pair
example_idx = 0
eng_indices, spa_indices = prepared_pairs[example_idx]

print("=== Example prepared pair ===")
print(f"Original English: {normalized_pairs[example_idx][0]}")
print(f"English tokens: {[eng_idx2word[i] for i in eng_indices if i != eng_word2idx['<pad>']]}")
print(f"English indices: {eng_indices}")

print(f"\nOriginal Spanish: {normalized_pairs[example_idx][1]}")
print(f"Spanish tokens: {[spa_idx2word[i] for i in spa_indices if i != spa_word2idx['<pad>']]}")
print(f"Spanish indices: {spa_indices}")


# %% [markdown]
# We'll create a custom Dataset class to handle the data efficiently during training.

# %%
class TranslationDataset(Dataset):
    """
    PyTorch Dataset for translation pairs
    """
    def __init__(self, pairs):
        self.pairs = pairs
    
    def __len__(self):
        return len(self.pairs)
    
    def __getitem__(self, idx):
        src_indices, tgt_indices = self.pairs[idx]
        
        # Convert to tensors
        src_tensor = torch.tensor(src_indices, dtype=torch.long)
        tgt_tensor = torch.tensor(tgt_indices, dtype=torch.long)
        
        return src_tensor, tgt_tensor


# %%
# Create the full dataset
full_dataset = TranslationDataset(prepared_pairs)

# Create subset datasets
train_dataset, validation_dataset, test_dataset = random_split(full_dataset, [0.8, 0.1, 0.1])

# Create data loaders
BATCH_SIZE = 64
train_dataloader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
validation_dataloader = DataLoader(validation_dataset, batch_size=BATCH_SIZE)

print("Number of training samples:", len(train_dataset))
print("Number of validation samples:", len(validation_dataset))
print("Number of test samples:", len(test_dataset))
print("Sentences shape:", tuple(train_dataset[0][0].shape))

# Test the data loader
for src_batch, tgt_batch in train_dataloader:
    print(f"\n=== First example in batch ===")
    src_tokens = [eng_idx2word[idx.item()] for idx in src_batch[0] if idx.item() != eng_word2idx['<pad>']]
    tgt_tokens = [spa_idx2word[idx.item()] for idx in tgt_batch[0] if idx.item() != spa_word2idx['<pad>']]
    print(f"Source (English): {' '.join(src_tokens)}")
    print(f"Target (Spanish): {' '.join(tgt_tokens)}")
    break


# %% [markdown]
# ## Build the Encoder-Decoder model

# %% [markdown]
# Before building the model, we need helper functions to create masks. Masks are crucial in transformer-based models to control what information the model can "see" during processing. They prevent the model from:
#
# - Paying attention to padding tokens (which are just placeholders)
# - Cheating by looking at future tokens during training
#
# When we batch sequences together, they often have different lengths. We pad shorter sequences with zeros to make all sequences the same length. The **padding mask** tells the model to ignore these padding positions.
#
# During training, the decoder generates tokens one at a time. To prevent it from "cheating" by looking at future tokens it hasn't generated yet, we use a **causal mask**.

# %%
def create_padding_mask(seq, pad_idx=0):
    """
    Create a mask to hide padding tokens
    Args:
        seq: Input sequence tensor [batch_size, seq_length]
        pad_idx: Index used for padding (usually 0)
    Returns:
        Boolean mask where True = ignore this position
    """
    return seq == pad_idx

def make_causal_mask(size):
    """
    Create a mask to hide future tokens (for decoder self-attention)
    Args:
        size: Sequence length
    Returns:
        Upper triangular matrix where True = ignore this position
    """
    mask = torch.triu(torch.ones(size, size), diagonal=1).bool()
    
    return mask


# %% [markdown]
# Transformers, unlike [Recurrent Neural Networks (RNNs)](https://en.wikipedia.org/wiki/Recurrent_neural_network) or [Long Short-Term Memory (LSTM)](https://en.wikipedia.org/wiki/Long_short-term_memory) networks, process all tokens in a sequence simultaneously through attention mechanisms. This parallel processing is powerful but comes with a limitation: the model has no inherent understanding of word order. Without position information, "The cat chased the dog" would be indistinguishable from "The dog chased the cat" to the model.
#
# Positional encoding solves this by adding position-dependent signals to the word embeddings. These signals use sinusoidal functions with different frequencies - think of it like giving each position in the sequence a unique "signature" that the model can learn to interpret. The clever use of sine and cosine functions at different frequencies allows the model to learn relative positions (how far apart two words are) and absolute positions (where in the sentence a word appears). This positional information is simply added to the word embeddings, allowing the model to distinguish between the same word appearing in different positions.

# %%
class PositionalEncoding(nn.Module):
    """
    Adds positional information to token embeddings using sinusoidal patterns.
    
    Since transformers don't have inherent notion of sequence order (unlike RNNs),
    we add positional encodings to give the model information about where each
    token appears in the sequence.
    """
    def __init__(self, max_len, d_model):
        """
        Initialize positional encoding matrix.
        
        Args:
            max_len (int): Maximum sequence length the model will handle
                            (e.g., 100 for sentences up to 100 tokens)
            d_model (int): Dimension of the model's embeddings 
                            (e.g., 256 or 512 - must match embedding size)
        
        Creates a fixed sinusoidal pattern matrix of shape [max_len, d_model]
        where each row represents the positional encoding for that position.
        """
        super().__init__()

        self.max_len = max_len
        self.d_model = d_model
        
        # Create positional encoding matrix
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len).unsqueeze(1).float()
        
        # Create div_term for the sinusoidal pattern
        div_term = torch.exp(torch.arange(0, d_model, 2).float() *
                            -(torch.log(torch.tensor(10000.0)) / d_model))
        
        # Apply sin to even indices
        pe[:, 0::2] = torch.sin(position * div_term)
        # Apply cos to odd indices  
        pe[:, 1::2] = torch.cos(position * div_term)
        
        # Register as buffer (not trained, but saved with model)
        self.register_buffer('pe', pe.unsqueeze(0))
        
    def forward(self, x):
        """
        Add positional encoding to input embeddings.
        
        Args:
            x (Tensor): Token embeddings of shape [batch_size, seq_len, d_model]
                        where seq_len <= max_len from initialization
        
        Returns:
            Tensor: Positional encodings of shape [batch_size, seq_len, d_model]
                    (same shape as input, ready to be added to embeddings)
        
        Example:
            If x represents embeddings for "I love cats" (3 tokens):
            - Input x shape: [batch_size, 3, 256]
            - Output shape: [batch_size, 3, 256]
            - Returns positions 0, 1, 2 encoded as 256-dim vectors
        """
        seq_len = x.size(1)
        
        return self.pe[:, :seq_len, :]


# %% [markdown]
# We'll build the **Encoder** component of our translation model. The encoder is responsible for reading and understanding the source language (English in our case) and creating a rich contextual representation that captures the meaning of the entire sentence.
#
# The encoder processes source sentences through the following steps:
#
# - **Token Embedding**: Convert word indices to dense vectors.
# - **Positional Encoding**: Add position information (since transformers don't inherently understand word order).
# - **Transformer Encoding**: Apply self-attention to understand relationships between all words in the source sentence.
# - **Output Memory**: Generate contextualized representations that the decoder will use for translation.

# %%
class Encoder(nn.Module):
    """
    Encoder: Processes the source language (English) and creates a context representation
    """
    def __init__(self, vocab_size, d_model=256, nhead=8, num_layers=3, dim_feedforward=512, max_len=100, dropout=0.1):
        super().__init__()

        # Token embedding: Converts word indices to vectors with input dimension vocab_size, output dimension d_model and the padding_idx being the index 0
        self.token_emb = nn.Embedding(vocab_size, d_model, padding_idx=0)
        
        # Generate the positional encoding, by calling the previous defined layer PositionalEncoding, with max length given by max_len and d_model being the embedding dimension
        self.pos_enc = PositionalEncoding(max_len, d_model)
        
        # Dropout for regularization
        self.dropout = nn.Dropout(dropout) 
        
        # Define the encoder, by calling nn.TransformerEncoderLayer with the appropriate parameters. Do not forget th pass the dropout value! Include the parameter batch_first = None
        enc_layer = nn.TransformerEncoderLayer(d_model, nhead, dim_feedforward, dropout, batch_first=True)

        # Set the transformer encoder layer by calling the nn.TransformerEncoder with the encoder_layer and the number of layers (given by the parameter)
        self.transformer_encoder = nn.TransformerEncoder(enc_layer, num_layers)

    def forward(self, src):
        """
        Args:
            src: Source language token indices [batch_size, seq_len]
        Returns:
            memory: Encoded representation [batch_size, seq_len, d_model]
        """
        # Create padding mask
        padding_mask = create_padding_mask(src)
        
        # Embed tokens and add positional encoding
        src = self.token_emb(src) + self.pos_enc(src)
        
        # Perform dropout using the dropout layer defined above.
        src = self.dropout(src)
        
        # Pass through transformer encoder, by generating the contextual representation and the padding mask, passed in the argument called src_key_padding_mask
        memory = self.transformer_encoder(src, src_key_padding_mask=padding_mask)
        
        return memory, padding_mask


# %% [markdown]
# We'll build the **Decoder** component specifically designed for translation and includes cross-attention to encoder outputs. The decoder processes target sentences through the following steps:
#
# - **Target Embedding & Positional Encoding**: Convert target language tokens to vectors with position information.
# - **Causal Masking**: Prevent decoder from seeing future tokens (maintains autoregressive property).
# - **Cross-Attention Decoder**: Use TransformerDecoderLayer that can attend to encoder memory.
# - **Output Projection**: Convert hidden states to target vocabulary probabilities.

# %%
class Decoder(nn.Module):
    """
    Decoder component for translation (works with encoder output)
    """
    def __init__(self, vocab_size, d_model=256, nhead=8, num_layers=3, dim_feedforward=512, max_len=100, dropout=0.1):
        super().__init__()

        self.d_model = d_model
        
        # Token embedding: Converts target word indices to vectors with input dimension vocab_size, output dimension d_model and the padding_idx being the index 0
        self.token_emb = nn.Embedding(vocab_size, d_model, padding_idx=0)
        
        # Generate the positional encoding for target sequence
        self.pos_enc = PositionalEncoding(max_len, d_model)
        
        # Dropout for regularization
        self.dropout = nn.Dropout(dropout) 
        
        # Define the decoder layer with the desired parameters
        dec_layer = nn.TransformerDecoderLayer(d_model, nhead, dim_feedforward, dropout, batch_first=True)
        
        # Set the transformer decoder by passing the decoder layer and the number of layers
        self.transformer_decoder = nn.TransformerDecoder(dec_layer, num_layers)
        
        # Output projection layer: Projects decoder output to target vocabulary size, it must input the d_model and output vocab_size
        self.output_projection = nn.Linear(d_model, vocab_size)
        
    def forward(self, tgt, memory, memory_padding_mask=None):
        """
        Args:
            tgt: Target language token indices [batch_size, tgt_seq_len]
            memory: Encoder output [batch_size, src_seq_len, d_model]
            memory_padding_mask: Mask for encoder padding [batch_size, src_seq_len]
        Returns:
            output: Predicted token logits [batch_size, tgt_seq_len, vocab_size]
        """
        # Create padding mask for target sequence
        tgt_padding_mask = create_padding_mask(tgt)
        
        # Create subsequent mask to prevent decoder from looking at future tokens
        tgt_seq_len = tgt.size(1)
        tgt_subsequent_mask = make_causal_mask(tgt_seq_len).to(tgt.device)

        # Convert into token embeddings
        tgt = self.token_emb(tgt)
        
        # Add positional encoding so model knows word positions
        tgt = tgt + self.pos_enc(tgt)
        
        # Apply dropout to embedded target
        tgt = self.dropout(tgt)
        
        # Pass through transformer decoder with cross-attention to encoder memory
        decoded = self.transformer_decoder(tgt, memory, tgt_mask=tgt_subsequent_mask, memory_mask=None, 
                                            tgt_key_padding_mask=tgt_padding_mask, memory_key_padding_mask=memory_padding_mask)

        # Project decoder output to vocabulary size
        output = self.output_projection(decoded)
        
        return output


# %% [markdown]
# Now it's time to bring the encoder and decoder together into a complete translation system. We'll create the **EncoderDecoder** model that orchestrates the full translation pipeline.

# %%
class EncoderDecoder(nn.Module):
    """
    Complete Encoder-Decoder translation model combining encoder and decoder modules
    """
    def __init__(self, src_vocab_size, tgt_vocab_size, d_model=256, nhead=8, num_enc_layers=3, 
                    num_dec_layers=3, dim_feedforward=512, max_len=100, dropout=0.1):
        super().__init__()

        # Initialize encoder for source language with source vocabulary size
        self.encoder = Encoder(vocab_size=src_vocab_size, d_model=d_model, nhead=nhead, num_layers=num_enc_layers, 
                                dim_feedforward=dim_feedforward, max_len=max_len, dropout=dropout)
        
        # Initialize translation decoder for target language with target vocabulary size  
        self.decoder = Decoder(vocab_size=tgt_vocab_size, d_model=d_model, nhead=nhead, num_layers=num_dec_layers,
                                dim_feedforward=dim_feedforward, max_len=max_len, dropout=dropout)
        
    def forward(self, src, tgt):
        """
        Args:
            x: Source language token indices [batch_size, src_seq_len]
            tgt: Target language token indices [batch_size, tgt_seq_len]
        Returns:
            output: Predicted token logits [batch_size, tgt_seq_len, tgt_vocab_size]
        """
        # Encode the source sequence to get memory and source padding mask
        memory, src_padding_mask = self.encoder(src)
        
        # Decode using encoder memory to generate target sequence predictions
        output = self.decoder(tgt, memory, src_padding_mask)
        
        return output


# %% [markdown]
# Create an instance of the Translator model with the vocabularies we built earlier.

# %%
# Get cpu, gpu or mps device for training
device = ("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
print(f"Using {device} device!\n")

# Model hyperparameters
D_MODEL = 256
NHEAD = 8
NUM_ENC_LAYERS = 3
NUM_DEC_LAYERS = 3
DIM_FEEDFORWARD = 512
DROPOUT = 0.1

# Create the model with dynamic vocabulary sizes
model = EncoderDecoder(
    src_vocab_size=len(eng_vocab),
    tgt_vocab_size=len(spa_vocab),  # Uses spanish vocab
    d_model=D_MODEL,
    nhead=NHEAD,
    num_enc_layers=NUM_ENC_LAYERS,
    num_dec_layers=NUM_DEC_LAYERS,
    dim_feedforward=DIM_FEEDFORWARD,
    max_len=max_length,
    dropout=DROPOUT
    )
model = model.to(device)

summary(model)


# %% [markdown]
# # Train the model

# %%
def train(model, loss_function, optimizer, dataloader, device):
    """
    Trains a PyTorch model for a single epoch.

    This function iterates over the training dataset, performs the forward and
    backward passes, and updates the model's weights. It also tracks the loss.
    """
    # Set the model to training mode (enables dropout, batch norm updates, etc.)
    model.train()
    # Get the number of batches in the dataloader
    number_batches = len(dataloader)
    # Initialize a running loss counter for the current epoch
    train_loss = 0

    # Iterate over batches of data from the dataloader
    for src, tgt in dataloader:
        # Move all tensors in the batch to the selected device
        src, tgt = src.to(device), tgt.to(device)
        # Prepare decoder input and target
        tgt_input = tgt[:, :-1]
        tgt_output = tgt[:, 1:].reshape(-1)
        # Clear any gradients from the previous iteration
        optimizer.zero_grad()
        # Perform a forward pass to get the model's outputs
        outputs = model(src, tgt_input)
        # Reshape for loss calculation
        outputs = outputs.reshape(-1, outputs.size(-1))
        # Calculate the loss based on the model's outputs
        loss = loss_function(outputs, tgt_output)
        # Perform a backward pass to compute gradients
        loss.backward()
        # Clip gradients
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        # Update the model's weights using the optimizer
        optimizer.step()
        # Add the loss from the current batch to the running total
        train_loss += loss.item()

    # Calculate the average loss for the entire epoch
    train_loss /= number_batches

    return train_loss

def validation(model, loss_function, dataloader, device):
    """
    Evaluates the model's loss on a validation dataset.

    This function sets the model to evaluation mode, iterates through the validation data,
    and calculates the loss.
    """
    model.eval()
    number_batches = len(dataloader)
    validation_loss = 0

    with torch.no_grad():
        for src, tgt in dataloader:
            src, tgt = src.to(device), tgt.to(device)
            tgt_input = tgt[:, :-1]
            tgt_output = tgt[:, 1:].reshape(-1)
            outputs = model(src, tgt_input)
            outputs = outputs.reshape(-1, outputs.size(-1))
            loss = loss_function(outputs, tgt_output)
            validation_loss += loss.item()

    validation_loss /= number_batches

    return validation_loss


# %%
# Initialize optimizer and loss function
optimizer = optim.Adam(model.parameters(), lr=0.001)
loss_function = nn.CrossEntropyLoss(ignore_index=0)  # Ignore padding tokens

# Train the model (increase number of epochs to get better results but longer training time)
epochs = 1
history = {"loss": [], "val_loss": []}

for epoch in range(epochs):
    start_time = datetime.now()
    loss = train(model, loss_function, optimizer, train_dataloader, device)
    val_loss = validation(model, loss_function, validation_dataloader, device)
    stop_time = datetime.now()

    history["loss"].append(loss)
    history["val_loss"].append(val_loss)

    print(f"Epoch {epoch + 1}/{epochs}")
    print(f"\telapsed time: {(stop_time - start_time).total_seconds():.3f}s - loss: {loss:.4f} - val_loss: {val_loss:.4f}")

# %% [markdown]
# Plot the training and validation losses to see how the model learned over time.

# %%
x_range = range(1, epochs + 1)

plt.figure()
plt.plot(x_range, history['loss'])
plt.plot(x_range, history['val_loss'])
plt.xlabel("Epochs")
plt.ylabel("Loss")
plt.legend(["Training", "Validation"])
plt.show()

# %% [markdown]
# ## Evaluate the model

# %% [markdown]
# We'll take some random samples from the test dataset and generate translations using the model.

# %%
# Put the model in eval mode
model.eval()

indexes = np.random.choice(range(len(test_dataset)), size=10, replace=False)
samples = [test_dataset[index] for index in indexes]
temperature = 1

print("=== Testing on the test dataset ===")

# Generate translation using autoregressive decoding
with torch.no_grad():
    for (src_indices, tgt_indices) in samples:
        # Add batch dimension
        src_tensor = src_indices.unsqueeze(0).to(device)
        # Get encoder output and source padding mask
        encoder_memory, src_padding_mask = model.encoder(src_tensor)
        # Start with <sos> token
        pred_indices = [spa_word2idx['<sos>']]
        
        for step in range(max_length - 1):
            # Create target tensor with only tokens generated so far
            pred_tensor = torch.tensor(pred_indices).unsqueeze(0).to(device)
            
            # Pass to decoder with encoder memory
            decoder_output = model.decoder(pred_tensor, memory=encoder_memory, memory_padding_mask=src_padding_mask)
            
            # Get prediction for the NEXT token (from last position)
            next_token_logits = decoder_output[0, -1, :]  # Last position predicts next token
            
            # Apply temperature for more diverse sampling
            if temperature != 1.0:
                next_token_logits = next_token_logits / temperature
            
            # Use sampling instead of pure greedy for better diversity
            if temperature > 1.0:
                probs = torch.softmax(next_token_logits, dim=-1)
                next_token = torch.multinomial(probs, 1).item()
            else:
                next_token = torch.argmax(next_token_logits).item()
            
            # Add predicted token to sequence
            pred_indices.append(next_token)
            
            # Stop if <eos> token is generated
            if next_token == spa_word2idx['<eos>']:
                break

        # Convert indices to words (exclude special tokens)
        translated_tokens = [spa_idx2word[idx] for idx in pred_indices 
                            if idx not in [spa_word2idx['<pad>'], spa_word2idx['<sos>'], spa_word2idx['<eos>']]]
        source_tokens = [eng_idx2word[idx] for idx in src_indices.tolist() 
                            if idx not in [eng_word2idx['<pad>'], eng_word2idx['<sos>'], eng_word2idx['<eos>']]]
        target_tokens = [spa_idx2word[idx] for idx in tgt_indices.tolist() 
                            if idx not in [spa_word2idx['<pad>'], spa_word2idx['<sos>'], spa_word2idx['<eos>']]]

        translation = ' '.join(translated_tokens)
        source = ' '.join(source_tokens)
        target = ' '.join(target_tokens)

        print("English:", source)
        print("Spanish:", target)
        print("Generated translation:", translation)
        print("-" * 50)
