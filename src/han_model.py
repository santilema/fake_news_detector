import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence


class WordAttention(nn.Module):
    """
    Word-level attention mechanism as described in the HAN paper.
    """

    def __init__(
        self, vocab_size, embed_dim, word_gru_hidden, word_gru_layers, word_att_dim
    ):
        super(WordAttention, self).__init__()

        # Word embedding layer
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0)

        # Bidirectional GRU for word-level encoding
        self.word_gru = nn.GRU(
            embed_dim,
            word_gru_hidden,
            num_layers=word_gru_layers,
            bidirectional=True,
            batch_first=True,
            dropout=0.1 if word_gru_layers > 1 else 0,
        )

        # Word attention mechanism
        self.word_attention = nn.Linear(2 * word_gru_hidden, word_att_dim)
        self.word_context_vector = nn.Linear(word_att_dim, 1, bias=False)

        self.dropout = nn.Dropout(0.1)

    def forward(self, sentences, word_lengths):

        batch_size, max_sent_len, max_word_len = sentences.size()

        # Reshape to process all sentences together
        sentences = sentences.view(
            -1, max_word_len
        )  # (batch_size*max_sent_len, max_word_len)
        word_lengths = word_lengths.view(-1)  # (batch_size*max_sent_len,)

        # Remove sentences with zero length
        valid_sentences = word_lengths > 0
        if not valid_sentences.any():
            # Handle case where all sentences are empty
            zero_output = torch.zeros(
                batch_size,
                max_sent_len,
                2 * self.word_gru.hidden_size,
                device=sentences.device,
            )
            zero_weights = torch.zeros(
                batch_size, max_sent_len, max_word_len, device=sentences.device
            )
            return zero_output, zero_weights

        # Process only valid sentences
        valid_sentences_data = sentences[valid_sentences]
        valid_word_lengths = word_lengths[valid_sentences]

        # Word embeddings
        embedded = self.embedding(
            valid_sentences_data
        )  # (valid_sents, max_word_len, embed_dim)
        embedded = self.dropout(embedded)

        # Pack sequences for efficient RNN processing
        packed_embedded = pack_padded_sequence(
            embedded, valid_word_lengths.cpu(), batch_first=True, enforce_sorted=False
        )

        # Bidirectional GRU
        packed_output, _ = self.word_gru(packed_embedded)
        word_outputs, _ = pad_packed_sequence(packed_output, batch_first=True)

        # Word attention mechanism
        att_weights = torch.tanh(
            self.word_attention(word_outputs)
        )  # (valid_sents, max_word_len, word_att_dim)
        att_weights = self.word_context_vector(att_weights).squeeze(
            -1
        )  # (valid_sents, max_word_len)

        # Create attention mask for padding tokens
        word_mask = (
            torch.arange(word_outputs.size(1), device=word_outputs.device)[None, :]
            < valid_word_lengths[:, None]
        )
        att_weights = att_weights.masked_fill(~word_mask, -float("inf"))
        att_weights = F.softmax(att_weights, dim=1)  # (valid_sents, max_word_len)

        # Apply attention weights
        sentence_vectors = torch.sum(
            word_outputs * att_weights.unsqueeze(-1), dim=1
        )  # (valid_sents, 2*word_gru_hidden)

        # Reconstruct full batch including zero vectors for invalid sentences
        full_sentence_vectors = torch.zeros(
            batch_size * max_sent_len,
            sentence_vectors.size(-1),
            device=sentences.device,
        )
        full_att_weights = torch.zeros(
            batch_size * max_sent_len, max_word_len, device=sentences.device
        )

        full_sentence_vectors[valid_sentences] = sentence_vectors
        full_att_weights[valid_sentences] = att_weights

        # Reshape back to original dimensions
        sentence_vectors = full_sentence_vectors.view(batch_size, max_sent_len, -1)
        word_att_weights = full_att_weights.view(batch_size, max_sent_len, max_word_len)

        return sentence_vectors, word_att_weights


class SentenceAttention(nn.Module):
    """
    Sentence-level attention mechanism as described in the HAN paper.
    """

    def __init__(
        self,
        word_gru_hidden,
        sent_gru_hidden,
        sent_gru_layers,
        sent_att_dim,
        num_classes,
    ):
        super(SentenceAttention, self).__init__()

        # Bidirectional GRU for sentence-level encoding
        self.sent_gru = nn.GRU(
            2 * word_gru_hidden,
            sent_gru_hidden,
            num_layers=sent_gru_layers,
            bidirectional=True,
            batch_first=True,
            dropout=0.1 if sent_gru_layers > 1 else 0,
        )

        # Sentence attention mechanism
        self.sent_attention = nn.Linear(2 * sent_gru_hidden, sent_att_dim)
        self.sent_context_vector = nn.Linear(sent_att_dim, 1, bias=False)

        # Final classification layer
        self.classifier = nn.Linear(2 * sent_gru_hidden, num_classes)

        self.dropout = nn.Dropout(0.1)

    def forward(self, sentence_vectors, sent_lengths):

        sentence_vectors = self.dropout(sentence_vectors)

        # Pack sequences for efficient RNN processing
        packed_sentences = pack_padded_sequence(
            sentence_vectors, sent_lengths.cpu(), batch_first=True, enforce_sorted=False
        )

        # Bidirectional GRU
        packed_output, _ = self.sent_gru(packed_sentences)
        sent_outputs, _ = pad_packed_sequence(packed_output, batch_first=True)

        # Sentence attention mechanism
        att_weights = torch.tanh(
            self.sent_attention(sent_outputs)
        )  # (batch_size, max_sent_len, sent_att_dim)
        att_weights = self.sent_context_vector(att_weights).squeeze(
            -1
        )  # (batch_size, max_sent_len)

        # Create attention mask for padding sentences
        sent_mask = (
            torch.arange(sent_outputs.size(1), device=sent_outputs.device)[None, :]
            < sent_lengths[:, None]
        )
        att_weights = att_weights.masked_fill(~sent_mask, -float("inf"))
        att_weights = F.softmax(att_weights, dim=1)  # (batch_size, max_sent_len)

        # Apply attention weights to get document representation
        doc_vectors = torch.sum(
            sent_outputs * att_weights.unsqueeze(-1), dim=1
        )  # (batch_size, 2*sent_gru_hidden)

        # Final classification
        logits = self.classifier(doc_vectors)  # (batch_size, num_classes)

        return logits, att_weights


class HierarchicalAttentionNetwork(nn.Module):
    """
    Complete Hierarchical Attention Network implementation.
    """

    def __init__(
        self,
        vocab_size,
        embed_dim,
        word_gru_hidden,
        word_gru_layers,
        word_att_dim,
        sent_gru_hidden,
        sent_gru_layers,
        sent_att_dim,
        num_classes,
        pretrained_embeddings=None,
    ):
        super(HierarchicalAttentionNetwork, self).__init__()

        self.word_attention = WordAttention(
            vocab_size, embed_dim, word_gru_hidden, word_gru_layers, word_att_dim
        )

        self.sentence_attention = SentenceAttention(
            word_gru_hidden, sent_gru_hidden, sent_gru_layers, sent_att_dim, num_classes
        )

        # Initialize embeddings with pre-trained vectors if provided
        if pretrained_embeddings is not None:
            self.word_attention.embedding.weight.data.copy_(
                torch.from_numpy(pretrained_embeddings)
            )
            # Freeze embedding layer if desired
            # self.word_attention.embedding.weight.requires_grad = False

        self._init_weights()

    def _init_weights(self):
        """Initialize model weights using Xavier/Glorot initialization."""
        for name, param in self.named_parameters():
            if "embedding" not in name:  # Don't reinitialize embeddings
                if param.dim() > 1:
                    nn.init.xavier_uniform_(param)
                else:
                    nn.init.zeros_(param)

    def forward(self, documents, word_lengths, sent_lengths):
        # Word-level attention
        sentence_vectors, word_att_weights = self.word_attention(
            documents, word_lengths
        )

        # Sentence-level attention
        logits, sent_att_weights = self.sentence_attention(
            sentence_vectors, sent_lengths
        )

        return logits, word_att_weights, sent_att_weights


# Example usage and training utilities
class HANTrainer:
    """Training utilities for Hierarchical Attention Network."""

    def __init__(self, model, device="cuda" if torch.cuda.is_available() else "cpu"):
        self.model = model.to(device)
        self.device = device
        self.criterion = nn.CrossEntropyLoss()

    def train_step(self, batch, optimizer):
        """Single training step."""
        self.model.train()
        documents, word_lengths, sent_lengths, labels = batch

        # Move to device
        documents = documents.to(self.device)
        word_lengths = word_lengths.to(self.device)
        sent_lengths = sent_lengths.to(self.device)
        labels = labels.to(self.device)

        optimizer.zero_grad()

        # Forward pass
        logits, _, _ = self.model(documents, word_lengths, sent_lengths)

        # Compute loss
        loss = self.criterion(logits, labels)

        # Backward pass
        loss.backward()

        # Gradient clipping to prevent exploding gradients
        torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=5.0)

        optimizer.step()

        # Compute accuracy
        predictions = torch.argmax(logits, dim=1)
        accuracy = (predictions == labels).float().mean()

        return loss.item(), accuracy.item()

    def evaluate(self, dataloader):
        """Evaluate model on validation/test set."""
        self.model.eval()
        total_loss = 0.0
        total_accuracy = 0.0
        num_batches = 0

        with torch.no_grad():
            for batch in dataloader:
                documents, word_lengths, sent_lengths, labels = batch

                # Move to device
                documents = documents.to(self.device)
                word_lengths = word_lengths.to(self.device)
                sent_lengths = sent_lengths.to(self.device)
                labels = labels.to(self.device)

                # Forward pass
                logits, _, _ = self.model(documents, word_lengths, sent_lengths)

                # Compute loss and accuracy
                loss = self.criterion(logits, labels)
                predictions = torch.argmax(logits, dim=1)
                accuracy = (predictions == labels).float().mean()

                total_loss += loss.item()
                total_accuracy += accuracy.item()
                num_batches += 1

        return total_loss / num_batches, total_accuracy / num_batches


# Example of how to create and use the model
def create_han_model(vocab_size=10000, embed_dim=200, num_classes=5):
    """Create a HAN model with default hyperparameters."""
    model = HierarchicalAttentionNetwork(
        vocab_size=vocab_size,
        embed_dim=embed_dim,
        word_gru_hidden=50,
        word_gru_layers=1,
        word_att_dim=100,
        sent_gru_hidden=50,
        sent_gru_layers=1,
        sent_att_dim=100,
        num_classes=num_classes,
    )
    return model


# Data preprocessing utilities
def pad_sequences_hierarchical(
    documents, max_sent_len=None, max_word_len=None, pad_token=0
):
    if max_sent_len is None:
        max_sent_len = max(len(doc) for doc in documents)
    if max_word_len is None:
        max_word_len = max(len(sent) for doc in documents for sent in doc)

    num_docs = len(documents)
    padded_docs = np.full(
        (num_docs, max_sent_len, max_word_len), pad_token, dtype=np.int64
    )
    word_lengths = np.zeros((num_docs, max_sent_len), dtype=np.int64)
    sent_lengths = np.zeros(num_docs, dtype=np.int64)

    for i, doc in enumerate(documents):
        sent_lengths[i] = min(len(doc), max_sent_len)
        for j, sent in enumerate(doc[:max_sent_len]):
            word_len = min(len(sent), max_word_len)
            word_lengths[i, j] = word_len
            padded_docs[i, j, :word_len] = sent[:word_len]

    return padded_docs, word_lengths, sent_lengths


# Example training loop
def train_han_model(model, train_loader, val_loader, num_epochs=10, lr=0.001):
    """
    Example training loop for HAN model.
    """
    trainer = HANTrainer(model)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-5)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=5, gamma=0.5)

    best_val_acc = 0.0

    for epoch in range(num_epochs):
        # Training
        model.train()
        train_loss = 0.0
        train_acc = 0.0
        num_batches = 0

        for batch in train_loader:
            loss, acc = trainer.train_step(batch, optimizer)
            train_loss += loss
            train_acc += acc
            num_batches += 1

        # Validation
        val_loss, val_acc = trainer.evaluate(val_loader)

        # Update learning rate
        scheduler.step()

        # Print progress
        print(f"Epoch {epoch+1}/{num_epochs}:")
        print(
            f"  Train Loss: {train_loss/num_batches:.4f}, Train Acc: {train_acc/num_batches:.4f}"
        )
        print(f"  Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.4f}")

        # Save best model
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save(model.state_dict(), "best_han_model.pth")

    print(f"Best validation accuracy: {best_val_acc:.4f}")


if __name__ == "__main__":

    # Model parameters
    vocab_size = 10000
    embed_dim = 200
    num_classes = 5

    # Create model
    model = create_han_model(vocab_size, embed_dim, num_classes)
    print(f"Model created with {sum(p.numel() for p in model.parameters())} parameters")

    batch_size = 2
    max_sent_len = 3
    max_word_len = 5

    # Create dummy data
    documents = torch.randint(1, vocab_size, (batch_size, max_sent_len, max_word_len))
    word_lengths = torch.randint(1, max_word_len + 1, (batch_size, max_sent_len))
    sent_lengths = torch.randint(1, max_sent_len + 1, (batch_size,))

    print("\nTesting forward pass...")
    with torch.no_grad():
        logits, word_att, sent_att = model(documents, word_lengths, sent_lengths)

    print(f"Output logits shape: {logits.shape}")
    print(f"Word attention weights shape: {word_att.shape}")
    print(f"Sentence attention weights shape: {sent_att.shape}")
    print("\nHierarchical Attention Network implementation complete!")
