import torch
from torch.serialization import add_safe_globals
import sklearn.preprocessing._label as _l
from tqdm import tqdm

# Import the HAN model (assuming it's saved as han_model.py)
from src.han_model import HierarchicalAttentionNetwork, HANTrainer


class ModelTrainer:
    """Complete training pipeline for HAN model."""

    def __init__(self, vocab_size, num_classes, label_encoder, device=None):
        self.vocab_size = vocab_size
        self.num_classes = num_classes
        self.label_encoder = label_encoder
        self.device = device or torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )

        # Model hyperparameters
        self.model_config = {
            "vocab_size": vocab_size,
            "embed_dim": 200,
            "word_gru_hidden": 50,
            "word_gru_layers": 1,
            "word_att_dim": 100,
            "sent_gru_hidden": 50,
            "sent_gru_layers": 1,
            "sent_att_dim": 100,
            "num_classes": num_classes,
        }

        # Create model
        self.model = HierarchicalAttentionNetwork(**self.model_config)
        self.trainer = HANTrainer(self.model, self.device)

        print(
            f"Model created with {sum(p.numel() for p in self.model.parameters()):,} parameters"
        )
        print(f"Using device: {self.device}")

    def train(
        self,
        train_loader,
        val_loader,
        num_epochs=10,
        learning_rate=0.001,
        save_path="best_han_model.pth",
        patience=3,
    ):
        # Training parameters
        optimizer = torch.optim.Adam(
            self.model.parameters(), lr=learning_rate, weight_decay=1e-5
        )
        scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=3, gamma=0.7)

        # Tracking best validation accuracy
        best_val_acc = 0.0
        patience_counter = 0
        train_history = []
        val_history = []

        print("Starting training...")
        print(f"Training samples:   {len(train_loader.dataset)}")
        print(f"Validation samples: {len(val_loader.dataset)}")

        for epoch in range(num_epochs):
            # 1) Training phase
            self.model.train()
            train_loss = 0.0
            train_acc = 0.0
            num_batches = 0

            progress_bar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{num_epochs}")
            for batch in progress_bar:
                loss, acc = self.trainer.train_step(batch, optimizer)
                train_loss += loss
                train_acc += acc
                num_batches += 1

                progress_bar.set_postfix({"Loss": f"{loss:.4f}", "Acc": f"{acc:.4f}"})

            avg_train_loss = train_loss / num_batches
            avg_train_acc = train_acc / num_batches

            # 2) Validation phase
            val_loss, val_acc = self.trainer.evaluate(val_loader)

            # 3) Scheduler step
            scheduler.step()

            # 4) Record history
            train_history.append({"loss": avg_train_loss, "accuracy": avg_train_acc})
            val_history.append({"loss": val_loss, "accuracy": val_acc})

            # 5) Print epoch metrics
            print(f"\nEpoch {epoch+1}/{num_epochs}:")
            print(f"  Train Loss: {avg_train_loss:.4f}, Train Acc: {avg_train_acc:.4f}")
            print(f"  Val   Loss: {val_loss:.4f}, Val   Acc: {val_acc:.4f}")
            print(f"  Learning Rate: {scheduler.get_last_lr()[0]:.6f}")

            # 6) Check for improvement
            if val_acc > best_val_acc:
                best_val_acc = val_acc
                patience_counter = 0

                # Save model checkpoint only if a valid path is provided
                if save_path is not None:
                    checkpoint = {
                        "model_state_dict": self.model.state_dict(),
                        "model_config": self.model_config,
                        "best_val_acc": best_val_acc,
                        "epoch": epoch + 1,
                        "optimizer_state_dict": optimizer.state_dict(),
                        "scheduler_state_dict": scheduler.state_dict(),
                        "label_encoder": self.label_encoder,  # ensure this exists on self
                    }
                    torch.save(checkpoint, save_path)
                    print(f"  ✓ New best model saved! Val Acc: {val_acc:.4f}")
            else:
                patience_counter += 1
                print(f"  No improvement. Patience: {patience_counter}/{patience}")

            # 7) Early stopping
            if patience_counter >= patience:
                print(f"Early stopping triggered after {epoch + 1} epochs")
                break

            print()

        print(f"Training completed! Best validation accuracy: {best_val_acc:.4f}")

        # 8) Load best model only if save_path is not None
        if save_path is not None:
            self.load_model(save_path)

        return {
            "best_val_acc": best_val_acc,
            "train_history": train_history,
            "val_history": val_history,
            "total_epochs": epoch + 1,
        }

    def evaluate(self, test_loader):
        """Evaluate model on test set."""
        print("Evaluating on test set...")
        test_loss, test_acc = self.trainer.evaluate(test_loader)
        print(f"Test Loss: {test_loss:.4f}, Test Acc: {test_acc:.4f}")
        return test_loss, test_acc

    def load_model(self, model_path):
        """Load model from checkpoint."""
        checkpoint = torch.load(
            model_path, map_location=self.device, weights_only=False
        )
        self.model.load_state_dict(checkpoint["model_state_dict"])
        print(f"Model loaded from {model_path}")
        return checkpoint

    def save_model(self, save_path, additional_data=None):
        """Save current model state."""
        checkpoint = {
            "model_state_dict": self.model.state_dict(),
            "model_config": self.model_config,
        }

        if additional_data:
            checkpoint.update(additional_data)

        torch.save(checkpoint, save_path)
        print(f"Model saved to {save_path}")


def load_trained_model(model_path="best_han_model.pth", device=None):
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Load checkpoint
    add_safe_globals([_l.LabelEncoder])
    checkpoint = torch.load(model_path, map_location=device, weights_only=False)

    # Create model with saved configuration
    model = HierarchicalAttentionNetwork(**checkpoint["model_config"])

    # Load trained weights
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device)
    model.eval()

    print(f"Model loaded from {model_path}")
    print(f"Best validation accuracy: {checkpoint.get('best_val_acc', 'N/A')}")

    return model, checkpoint["model_config"], checkpoint


def predict_single_text(
    model,
    preprocessor,
    label_encoder,
    text,
    device=None,
    max_sentences=20,
    max_words_per_sentence=50,
):
    if device is None:
        device = next(model.parameters()).device

    model.eval()

    # Import here to avoid circular imports
    from src.data_preprocessor import pad_sequences_hierarchical

    # Preprocess text
    hierarchical_doc = preprocessor.text_to_hierarchical_indices(
        text, max_sentences, max_words_per_sentence
    )

    # Pad sequences
    padded_docs, word_lengths, sent_lengths = pad_sequences_hierarchical(
        [hierarchical_doc]
    )

    # Convert to tensors
    documents = torch.tensor(padded_docs, dtype=torch.long).to(device)
    word_lengths = torch.tensor(word_lengths, dtype=torch.long).to(device)
    sent_lengths = torch.tensor(sent_lengths, dtype=torch.long).to(device)

    with torch.no_grad():
        logits, word_att_weights, sent_att_weights = model(
            documents, word_lengths, sent_lengths
        )

        # Get prediction
        probabilities = torch.softmax(logits, dim=1)
        predicted_label_idx = torch.argmax(probabilities, dim=1).item()
        predicted_label = label_encoder.inverse_transform([predicted_label_idx])[0]
        confidence = probabilities[0, predicted_label_idx].item()

    return {
        "predicted_label": predicted_label,
        "confidence": confidence,
        "probabilities": probabilities[0].cpu().numpy(),
        "word_attention": word_att_weights[0].cpu().numpy(),
        "sentence_attention": sent_att_weights[0].cpu().numpy(),
        "all_labels": label_encoder.classes_,
    }


def get_model_predictions(model, data_loader, label_encoder, device=None):
    if device is None:
        device = next(model.parameters()).device

    model.eval()

    all_predictions = []
    all_true_labels = []
    all_probabilities = []

    with torch.no_grad():
        for batch in tqdm(data_loader, desc="Getting predictions"):
            documents, word_lengths, sent_lengths, labels = batch

            # Move to device
            documents = documents.to(device)
            word_lengths = word_lengths.to(device)
            sent_lengths = sent_lengths.to(device)

            # Forward pass
            logits, _, _ = model(documents, word_lengths, sent_lengths)

            # Get predictions and probabilities
            probabilities = torch.softmax(logits, dim=1)
            predictions = torch.argmax(probabilities, dim=1)

            all_predictions.extend(predictions.cpu().numpy())
            all_true_labels.extend(labels.numpy())
            all_probabilities.extend(probabilities.cpu().numpy())

    # Convert to label names
    predicted_labels = label_encoder.inverse_transform(all_predictions)
    true_labels = label_encoder.inverse_transform(all_true_labels)

    return {
        "predictions": predicted_labels,
        "true_labels": true_labels,
        "probabilities": all_probabilities,
        "prediction_indices": all_predictions,
        "true_label_indices": all_true_labels,
    }
