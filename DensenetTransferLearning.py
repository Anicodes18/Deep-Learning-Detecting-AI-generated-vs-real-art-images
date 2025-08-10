import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms, models
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, roc_auc_score, roc_curve, auc, precision_score, recall_score, f1_score
from sklearn.model_selection import train_test_split
import os
from PIL import Image
import numpy as np
from tqdm import tqdm
import matplotlib.pyplot as plt
import seaborn as sns
import random

class AIRealDataset(Dataset):
    """Custom dataset for AI vs Real images"""

    def __init__(self, image_paths, labels, transform=None):
        self.image_paths = image_paths
        self.labels = labels
        self.transform = transform

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        img_path = self.image_paths[idx]
        image = Image.open(img_path).convert('RGB')
        label = self.labels[idx]

        if self.transform:
            image = self.transform(image)

        return image, label

def load_and_split_data(data_dir, train_ratio=0.7, val_ratio=0.15, test_ratio=0.15, random_seed=42):
    """Load and split data into train, validation, and test sets"""

    # Set random seed for reproducibility
    random.seed(random_seed)
    np.random.seed(random_seed)

    # Verify ratios sum to 1
    assert abs(train_ratio + val_ratio + test_ratio - 1.0) < 1e-6, "Ratios must sum to 1.0"

    ai_dir = os.path.join(data_dir, 'ai_generated')
    real_dir = os.path.join(data_dir, 'real')

    # Collect AI generated images (label = 0)
    ai_images = []
    if os.path.exists(ai_dir):
        for img_name in os.listdir(ai_dir):
            if img_name.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp', '.tiff')):
                ai_images.append(os.path.join(ai_dir, img_name))

    # Collect real images (label = 1)
    real_images = []
    if os.path.exists(real_dir):
        for img_name in os.listdir(real_dir):
            if img_name.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp', '.tiff')):
                real_images.append(os.path.join(real_dir, img_name))

    print(f"Found {len(ai_images)} AI-generated images")
    print(f"Found {len(real_images)} real images")
    print(f"Total images: {len(ai_images) + len(real_images)}")

    # Create labels
    ai_labels = [0] * len(ai_images)
    real_labels = [1] * len(real_images)

    # Combine all data
    all_images = ai_images + real_images
    all_labels = ai_labels + real_labels

    # First split: separate test set
    train_val_images, test_images, train_val_labels, test_labels = train_test_split(
        all_images, all_labels,
        test_size=test_ratio,
        random_state=random_seed,
        stratify=all_labels  # Ensure balanced split
    )

    # Second split: separate train and validation from remaining data
    val_size_adjusted = val_ratio / (train_ratio + val_ratio)  # Adjust val ratio for remaining data
    train_images, val_images, train_labels, val_labels = train_test_split(
        train_val_images, train_val_labels,
        test_size=val_size_adjusted,
        random_state=random_seed,
        stratify=train_val_labels
    )

    # Print split statistics
    print(f"\nData split:")
    print(f"Training: {len(train_images)} images ({len(train_images)/len(all_images)*100:.1f}%)")
    print(f"  - AI generated: {sum(1 for label in train_labels if label == 0)}")
    print(f"  - Real: {sum(1 for label in train_labels if label == 1)}")

    print(f"Validation: {len(val_images)} images ({len(val_images)/len(all_images)*100:.1f}%)")
    print(f"  - AI generated: {sum(1 for label in val_labels if label == 0)}")
    print(f"  - Real: {sum(1 for label in val_labels if label == 1)}")

    print(f"Testing: {len(test_images)} images ({len(test_images)/len(all_images)*100:.1f}%)")
    print(f"  - AI generated: {sum(1 for label in test_labels if label == 0)}")
    print(f"  - Real: {sum(1 for label in test_labels if label == 1)}")

    return train_images, train_labels, val_images, val_labels, test_images, test_labels

class AIRealClassifierDenseNet(nn.Module):
    """Transfer learning model for AI vs Real classification using DenseNet"""

    def __init__(self, num_classes=2, densenet_variant='densenet121', pretrained=True, freeze_layers=True):
        super(AIRealClassifierDenseNet, self).__init__()

        # Load pre-trained DenseNet
        if densenet_variant == 'densenet121':
            self.backbone = models.densenet121(weights=models.DenseNet121_Weights.DEFAULT if pretrained else None)
        elif densenet_variant == 'densenet161':
            self.backbone = models.densenet161(weights=models.DenseNet161_Weights.DEFAULT if pretrained else None)
        elif densenet_variant == 'densenet169':
            self.backbone = models.densenet169(weights=models.DenseNet169_Weights.DEFAULT if pretrained else None)
        elif densenet_variant == 'densenet201':
            self.backbone = models.densenet201(weights=models.DenseNet201_Weights.DEFAULT if pretrained else None)
        else:
            raise ValueError(f"Unsupported DenseNet variant: {densenet_variant}")

        # Optionally freeze early layers
        if freeze_layers:
            # Freeze all layers except the last dense block and transition
            for name, param in self.backbone.named_parameters():
                if 'denseblock4' not in name and 'classifier' not in name:
                    param.requires_grad = False

        # Get the number of features from the original classifier
        num_features = self.backbone.classifier.in_features

        # Replace the classifier with our custom head
        self.backbone.classifier = nn.Sequential(
            nn.Dropout(0.5),
            nn.Linear(num_features, 512),
            nn.ReLU(inplace=True),
            nn.BatchNorm1d(512),
            nn.Dropout(0.3),
            nn.Linear(512, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(0.2),
            nn.Linear(256, num_classes)
        )

    def forward(self, x):
        return self.backbone(x)

def get_transforms():
    """Define data transforms for training and validation"""

    train_transform = transforms.Compose([
        transforms.Resize((224, 224)),  # DenseNet expects 224x224
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomVerticalFlip(p=0.1),
        transforms.RandomRotation(degrees=20),
        transforms.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.3, hue=0.1),
        transforms.RandomGrayscale(p=0.05),
        transforms.RandomAffine(degrees=0, translate=(0.1, 0.1), scale=(0.9, 1.1)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225])  # ImageNet normalization
    ])

    val_transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225])
    ])

    return train_transform, val_transform

def train_model(model, train_loader, val_loader, num_epochs=15, learning_rate=0.001, patience=5):
    """Train the model with early stopping"""

    device = get_device()
    model.to(device)

    # Use focal loss for better handling of class imbalance (if any)
    criterion = nn.CrossEntropyLoss(label_smoothing=0.1)

    # Use different learning rates for backbone and classifier
    backbone_params = []
    classifier_params = []

    for name, param in model.named_parameters():
        if 'classifier' in name:
            classifier_params.append(param)
        else:
            backbone_params.append(param)

    optimizer = optim.AdamW([
        {'params': backbone_params, 'lr': learning_rate * 0.1},  # Lower LR for pretrained layers
        {'params': classifier_params, 'lr': learning_rate}       # Higher LR for new classifier
    ], weight_decay=1e-4)

    # Cosine annealing scheduler
    scheduler = optim.lr_scheduler.CosineAnnealingWarmRestarts(optimizer, T_0=5, T_mult=2)

    train_losses = []
    val_losses = []
    train_accuracies = []
    val_accuracies = []

    best_val_acc = 0.0
    patience_counter = 0

    for epoch in range(num_epochs):
        # Training phase
        model.train()
        running_loss = 0.0
        correct_train = 0
        total_train = 0

        train_pbar = tqdm(train_loader, desc=f'Epoch {epoch+1}/{num_epochs} [Train]')
        for batch_idx, (images, labels) in enumerate(train_pbar):
            images, labels = images.to(device), labels.to(device)

            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()

            # Gradient clipping for stability
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)

            optimizer.step()

            running_loss += loss.item()
            _, predicted = torch.max(outputs.data, 1)
            total_train += labels.size(0)
            correct_train += (predicted == labels).sum().item()

            if batch_idx % 10 == 0:
                train_pbar.set_postfix({
                    'Loss': f'{loss.item():.4f}',
                    'Acc': f'{100 * correct_train / total_train:.2f}%'
                })

        train_acc = 100 * correct_train / total_train
        train_loss = running_loss / len(train_loader)

        # Validation phase
        model.eval()
        val_loss = 0.0
        correct_val = 0
        total_val = 0

        with torch.no_grad():
            val_pbar = tqdm(val_loader, desc=f'Epoch {epoch+1}/{num_epochs} [Val]')
            for images, labels in val_pbar:
                images, labels = images.to(device), labels.to(device)
                outputs = model(images)
                loss = criterion(outputs, labels)

                val_loss += loss.item()
                _, predicted = torch.max(outputs.data, 1)
                total_val += labels.size(0)
                correct_val += (predicted == labels).sum().item()

        val_acc = 100 * correct_val / total_val
        val_loss = val_loss / len(val_loader)

        # Store metrics
        train_losses.append(train_loss)
        val_losses.append(val_loss)
        train_accuracies.append(train_acc)
        val_accuracies.append(val_acc)

        print(f'Epoch [{epoch+1}/{num_epochs}]')
        print(f'Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.2f}%')
        print(f'Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.2f}%')
        print(f'Learning Rate: {optimizer.param_groups[0]["lr"]:.2e}')
        print('-' * 50)

        # Early stopping and model saving
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            patience_counter = 0
            torch.save({
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'val_acc': val_acc,
                'epoch': epoch
            }, 'best_ai_real_densenet_classifier.pth')
            print(f'New best model saved with validation accuracy: {val_acc:.2f}%')
        else:
            patience_counter += 1

        if patience_counter >= patience:
            print(f'Early stopping triggered after {patience} epochs without improvement')
            break

        scheduler.step()

    return train_losses, val_losses, train_accuracies, val_accuracies


def get_device():
    return torch.accelerator.current_accelerator() if torch.accelerator.is_available() else torch.device('cpu')


def evaluate_model(model, test_loader):
    """Evaluate the model on test set"""

    device = get_device()
    model.to(device)
    model.eval()

    all_predictions = []
    all_labels = []
    all_probabilities = []
    one_d_all_probabilities = []

    with torch.no_grad():
        for images, labels in tqdm(test_loader, desc='Evaluating'):
            images = images.to(device)
            outputs = model(images)
            probabilities = torch.softmax(outputs, dim=1)
            _, predicted = torch.max(outputs, 1)

            all_predictions.extend(predicted.cpu().numpy())
            all_labels.extend(labels.numpy())
            # all_probabilities.extend(probabilities.cpu().numpy())
            all_probabilities.extend(probabilities[:, 1].cpu().numpy())

    # Calculate metrics
    accuracy = accuracy_score(all_labels, all_predictions)
    print(f'Test Accuracy: {accuracy:.4f}')

    # Calculate AUC
    auc_score = roc_auc_score(all_labels, all_probabilities)
    print(f'AUC Score: {auc_score:.4f}')

    # Classification report
    class_names = ['AI Generated', 'Real']
    print('\nClassification Report:')
    print(classification_report(all_labels, all_predictions, target_names=class_names))

    # Confusion matrix
    cm = confusion_matrix(all_labels, all_predictions)
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=class_names, yticklabels=class_names)
    plt.title('Confusion Matrix - DenseNet AI vs Real Classifier')
    plt.ylabel('True Label')
    plt.xlabel('Predicted Label')
    plt.tight_layout()
    plt.savefig('confusion_matrix_densenet.png', dpi=300, bbox_inches='tight')
    plt.show()

    return accuracy, auc_score, all_predictions, all_labels, all_probabilities

def plot_training_history(train_losses, val_losses, train_accuracies, val_accuracies):
    """Plot training history"""

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5))

    # Loss plot
    ax1.plot(train_losses, label='Training Loss', marker='o', linewidth=2)
    ax1.plot(val_losses, label='Validation Loss', marker='s', linewidth=2)
    ax1.set_title('Training and Validation Loss - DenseNet')
    ax1.set_xlabel('Epoch')
    ax1.set_ylabel('Loss')
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    # Accuracy plot
    ax2.plot(train_accuracies, label='Training Accuracy', marker='o', linewidth=2)
    ax2.plot(val_accuracies, label='Validation Accuracy', marker='s', linewidth=2)
    ax2.set_title('Training and Validation Accuracy - DenseNet')
    ax2.set_xlabel('Epoch')
    ax2.set_ylabel('Accuracy (%)')
    ax2.legend()
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig('training_history_densenet.png', dpi=300, bbox_inches='tight')
    plt.show()

def main():
    """Main training and evaluation pipeline"""

    # Set random seeds for reproducibility
    torch.manual_seed(42)
    np.random.seed(42)
    random.seed(42)

    # Enable deterministic behavior
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

    # Hyperparameters
    batch_size = 16  # Reduced batch size for DenseNet (memory efficiency)
    num_epochs = 20
    learning_rate = 0.001
    densenet_variant = 'densenet121'  # Options: densenet121, densenet161, densenet169, densenet201

    # Data path
    data_dir = 'data'  # Adjust this path to your data directory

    # Split ratios
    train_ratio = 0.7
    val_ratio = 0.15
    test_ratio = 0.15

    print("Loading and splitting data...")
    train_paths, train_labels, val_paths, val_labels, test_paths, test_labels = load_and_split_data(
        data_dir, train_ratio, val_ratio, test_ratio, random_seed=42
    )

    # Get transforms
    train_transform, val_transform = get_transforms()

    # Create datasets
    train_dataset = AIRealDataset(train_paths, train_labels, transform=train_transform)
    val_dataset = AIRealDataset(val_paths, val_labels, transform=val_transform)
    test_dataset = AIRealDataset(test_paths, test_labels, transform=val_transform)

    print(f'\nDataset sizes:')
    print(f'Train samples: {len(train_dataset)}')
    print(f'Validation samples: {len(val_dataset)}')
    print(f'Test samples: {len(test_dataset)}')

    # Create data loaders
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True,
                              num_workers=4, pin_memory=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False,
                            num_workers=4, pin_memory=True)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False,
                             num_workers=4, pin_memory=True)

    # Create model
    model = AIRealClassifierDenseNet(
        num_classes=2,
        densenet_variant=densenet_variant,
        pretrained=True,
        freeze_layers=True
    )

    # Count parameters
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

    print(f'\nUsing device: {get_device()}')
    print(f'DenseNet variant: {densenet_variant}')
    print(f'Total parameters: {total_params:,}')
    print(f'Trainable parameters: {trainable_params:,}')

    # Train model
    print('\nStarting training...')
    train_losses, val_losses, train_accs, val_accs = train_model(
        model, train_loader, val_loader, num_epochs, learning_rate
    )

    # Plot training history
    plot_training_history(train_losses, val_losses, train_accs, val_accs)

    # Load best model for evaluation
    checkpoint = torch.load('best_ai_real_densenet_classifier.pth')
    model.load_state_dict(checkpoint['model_state_dict'])
    print(f'Loaded best model from epoch {checkpoint["epoch"]} with val acc: {checkpoint["val_acc"]:.2f}%')

    # Evaluate on test set
    print('\nEvaluating on test set...')
    test_accuracy, auc_score, predictions, labels, probabilities = evaluate_model(model, test_loader)

    optimal_threshold, roc_auc, pr_auc = plot_detailed_auc_analysis(labels, probabilities)

    print(f'\nFinal Results:')
    print(f'Test Accuracy: {test_accuracy:.4f}')
    print(f'ROC AUC: {roc_auc:.4f}')
    print(f'PR AUC: {pr_auc:.4f}')
    print(f'Optimal Threshold: {optimal_threshold:.4f}')

    print(f'\nFinal Test Accuracy: {test_accuracy:.4f}')

    return model, test_accuracy

# Utility functions
def predict_single_image(model_path, image_path, densenet_variant='densenet121'):
    """Predict whether a single image is AI-generated or real"""

    device = get_device()

    # Load model
    model = AIRealClassifierDenseNet(num_classes=2, densenet_variant=densenet_variant, pretrained=False)
    checkpoint = torch.load(model_path, map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.to(device)
    model.eval()

    # Prepare image
    _, val_transform = get_transforms()
    image = Image.open(image_path).convert('RGB')
    image_tensor = val_transform(image).unsqueeze(0).to(device)

    # Make prediction
    with torch.no_grad():
        outputs = model(image_tensor)
        probabilities = torch.softmax(outputs, dim=1)
        _, predicted = torch.max(outputs, 1)

    class_names = ['AI Generated', 'Real']
    predicted_class = class_names[predicted.item()]
    confidence = probabilities[0][predicted.item()].item()
    ai_prob = probabilities[0][0].item()
    real_prob = probabilities[0][1].item()

    print(f'Image: {os.path.basename(image_path)}')
    print(f'Prediction: {predicted_class}')
    print(f'Confidence: {confidence:.4f}')
    print(f'AI Probability: {ai_prob:.4f}')
    print(f'Real Probability: {real_prob:.4f}')

    return predicted_class, confidence, ai_prob, real_prob

def analyze_dataset_balance(labels):
    """Analyze the balance of the dataset"""
    ai_count = sum(1 for label in labels if label == 0)
    real_count = sum(1 for label in labels if label == 1)
    total = len(labels)

    print(f"Dataset Analysis:")
    print(f"AI Generated: {ai_count} ({ai_count/total*100:.1f}%)")
    print(f"Real Images: {real_count} ({real_count/total*100:.1f}%)")
    print(f"Total: {total}")
    print(f"Balance Ratio (AI:Real): {ai_count/real_count:.2f}:1")


def plot_detailed_auc_analysis(all_labels, all_probabilities, save_path='auc_analysis.png'):
    """Create detailed AUC analysis plots"""

    # Calculate ROC curve
    fpr, tpr, thresholds = roc_curve(all_labels, all_probabilities)
    roc_auc = auc(fpr, tpr)

    # Create subplot figure
    fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(15, 12))

    # 1. ROC Curve with optimal threshold
    ax1.plot(fpr, tpr, color='darkorange', lw=2,
             label=f'ROC curve (AUC = {roc_auc:.3f})')
    ax1.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')

    # Find optimal threshold (Youden's J statistic)
    optimal_idx = np.argmax(tpr - fpr)
    optimal_threshold = thresholds[optimal_idx]
    ax1.plot(fpr[optimal_idx], tpr[optimal_idx], 'ro', markersize=8,
             label=f'Optimal Threshold = {optimal_threshold:.3f}')

    ax1.set_xlim([0.0, 1.0])
    ax1.set_ylim([0.0, 1.05])
    ax1.set_xlabel('False Positive Rate')
    ax1.set_ylabel('True Positive Rate')
    ax1.set_title('ROC Curve with Optimal Threshold')
    ax1.legend(loc="lower right")
    ax1.grid(True, alpha=0.3)

    # 2. Threshold vs Precision/Recall/F1
    from sklearn.metrics import precision_recall_curve, f1_score

    thresholds_range = np.linspace(0, 1, 100)
    precisions, recalls, f1_scores = [], [], []

    for thresh in thresholds_range:
        y_pred_thresh = (np.array(all_probabilities) >= thresh).astype(int)
        if len(np.unique(y_pred_thresh)) > 1:  # Avoid division by zero
            precisions.append(precision_score(all_labels, y_pred_thresh))
            recalls.append(recall_score(all_labels, y_pred_thresh))
            f1_scores.append(f1_score(all_labels, y_pred_thresh))
        else:
            precisions.append(0)
            recalls.append(0)
            f1_scores.append(0)

    ax2.plot(thresholds_range, precisions, label='Precision', color='blue')
    ax2.plot(thresholds_range, recalls, label='Recall', color='red')
    ax2.plot(thresholds_range, f1_scores, label='F1-Score', color='green')
    ax2.axvline(x=optimal_threshold, color='black', linestyle='--',
                label=f'Optimal Threshold = {optimal_threshold:.3f}')
    ax2.set_xlabel('Threshold')
    ax2.set_ylabel('Score')
    ax2.set_title('Metrics vs Threshold')
    ax2.legend()
    ax2.grid(True, alpha=0.3)

    # 3. Precision-Recall Curve
    precision, recall, pr_thresholds = precision_recall_curve(all_labels, all_probabilities)
    pr_auc = auc(recall, precision)

    ax3.plot(recall, precision, color='purple', lw=2,
             label=f'PR curve (AUC = {pr_auc:.3f})')
    ax3.set_xlabel('Recall')
    ax3.set_ylabel('Precision')
    ax3.set_title('Precision-Recall Curve')
    ax3.legend()
    ax3.grid(True, alpha=0.3)

    # 4. Score Distribution by Class
    ai_scores = [prob for prob, label in zip(all_probabilities, all_labels) if label == 0]
    real_scores = [prob for prob, label in zip(all_probabilities, all_labels) if label == 1]

    ax4.hist(ai_scores, bins=30, alpha=0.7, label='AI Generated', color='red', density=True)
    ax4.hist(real_scores, bins=30, alpha=0.7, label='Real', color='blue', density=True)
    ax4.axvline(x=optimal_threshold, color='black', linestyle='--',
                label=f'Optimal Threshold = {optimal_threshold:.3f}')
    ax4.set_xlabel('Prediction Score (Probability of Real)')
    ax4.set_ylabel('Density')
    ax4.set_title('Score Distribution by Class')
    ax4.legend()
    ax4.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.show()

    # Print detailed metrics at optimal threshold
    y_pred_optimal = (np.array(all_probabilities) >= optimal_threshold).astype(int)
    print(f"\nMetrics at Optimal Threshold ({optimal_threshold:.3f}):")
    print(f"Accuracy: {accuracy_score(all_labels, y_pred_optimal):.4f}")
    print(f"Precision: {precision_score(all_labels, y_pred_optimal):.4f}")
    print(f"Recall: {recall_score(all_labels, y_pred_optimal):.4f}")
    print(f"F1-Score: {f1_score(all_labels, y_pred_optimal):.4f}")

    return optimal_threshold, roc_auc, pr_auc

if __name__ == '__main__':
    main()