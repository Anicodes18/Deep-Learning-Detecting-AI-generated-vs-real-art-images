import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms, models
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, roc_curve, roc_auc_score, precision_score, recall_score, f1_score, auc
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

class AIRealClassifier(nn.Module):
    """Transfer learning model for AI vs Real classification"""

    def __init__(self, num_classes=2, pretrained=True):
        super(AIRealClassifier, self).__init__()

        # Load pre-trained ResNet50
        self.pretrained = pretrained
        self.backbone = models.resnet50(weights=models.ResNet50_Weights.DEFAULT)

        # Freeze early layers (optional - can be unfrozen for fine-tuning)
        for param in list(self.backbone.parameters())[:-20]:
            param.requires_grad = False

        # Replace the final fully connected layer
        num_features = self.backbone.fc.in_features
        self.backbone.fc = nn.Sequential(
            nn.Dropout(0.5),
            nn.Linear(num_features, 512),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(512, num_classes)
        )

    def forward(self, x):
        return self.backbone(x)

def get_transforms():
    """Define data transforms for training and validation"""

    train_transform = transforms.Compose([
        transforms.Resize((224, 224)),  # ResNet expects 224x224
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomRotation(degrees=15),
        transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1),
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

def train_model(model, train_loader, val_loader, num_epochs=10, learning_rate=0.001):
    """Train the model"""

    device = get_device()
    model.to(device)

    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=learning_rate, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=5, gamma=0.1)

    train_losses = []
    val_losses = []
    train_accuracies = []
    val_accuracies = []

    best_val_acc = 0.0

    for epoch in range(num_epochs):
        # Training phase
        model.train()
        running_loss = 0.0
        correct_train = 0
        total_train = 0

        train_pbar = tqdm(train_loader, desc=f'Epoch {epoch+1}/{num_epochs} [Train]')
        for images, labels in train_pbar:
            images, labels = images.to(device), labels.to(device)

            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            running_loss += loss.item()
            _, predicted = torch.max(outputs.data, 1)
            total_train += labels.size(0)
            correct_train += (predicted == labels).sum().item()

            train_pbar.set_postfix({'Loss': f'{loss.item():.4f}'})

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
        print('-' * 50)

        # Save best model
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save(model.state_dict(), 'best_ai_real_classifier.pth')

        scheduler.step()

    return train_losses, val_losses, train_accuracies, val_accuracies

def evaluate_model(model, test_loader):

    device = get_device()
    model.to(device)
    model.eval()

    all_predictions = []
    all_labels = []
    all_probabilities = []

    with torch.no_grad():
        for images, labels in tqdm(test_loader, desc='Evaluating'):
            images = images.to(device)
            outputs = model(images)
            probabilities = torch.softmax(outputs, dim=1)
            _, predicted = torch.max(outputs, 1)

            all_predictions.extend(predicted.cpu().numpy())
            all_labels.extend(labels.numpy())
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

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))

    # Confusion matrix
    cm = confusion_matrix(all_labels, all_predictions)
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=class_names, yticklabels=class_names)
    plt.title('Confusion Matrix')
    plt.ylabel('True Label')
    plt.xlabel('Predicted Label')
    plt.tight_layout()
    plt.savefig('confusion_matrix.png', dpi=300, bbox_inches='tight')
    plt.show()

    return accuracy, auc_score, all_predictions, all_labels, all_probabilities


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


def get_device():
    return torch.accelerator.current_accelerator() if torch.accelerator.is_available() else torch.device('cpu')


def plot_training_history(train_losses, val_losses, train_accuracies, val_accuracies):
    """Plot training history"""

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5))

    # Loss plot
    ax1.plot(train_losses, label='Training Loss', marker='o')
    ax1.plot(val_losses, label='Validation Loss', marker='s')
    ax1.set_title('Training and Validation Loss')
    ax1.set_xlabel('Epoch')
    ax1.set_ylabel('Loss')
    ax1.legend()
    ax1.grid(True)

    # Accuracy plot
    ax2.plot(train_accuracies, label='Training Accuracy', marker='o')
    ax2.plot(val_accuracies, label='Validation Accuracy', marker='s')
    ax2.set_title('Training and Validation Accuracy')
    ax2.set_xlabel('Epoch')
    ax2.set_ylabel('Accuracy (%)')
    ax2.legend()
    ax2.grid(True)

    plt.tight_layout()
    plt.savefig('training_history.png', dpi=300, bbox_inches='tight')
    plt.show()

def main():
    """Main training and evaluation pipeline"""

    # Set random seeds for reproducibility
    torch.manual_seed(42)
    np.random.seed(42)
    random.seed(42)

    # Hyperparameters
    batch_size = 32
    num_epochs = 15
    learning_rate = 0.001

    # Data path - your main data directory containing 'ai_generated' and 'real' folders
    data_dir = 'data'  # Adjust this path to your data directory

    # Split ratios (must sum to 1.0)
    train_ratio = 0.7   # 70% for training
    val_ratio = 0.15    # 15% for validation
    test_ratio = 0.15   # 15% for testing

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
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=4)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=4)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False, num_workers=4)

    # Create model
    model = AIRealClassifier(num_classes=2, pretrained=True)

    print(f'\nUsing device: {torch.accelerator.current_accelerator() if torch.accelerator.is_available() else torch.device("cpu")}')
    print(f'Model parameters: {sum(p.numel() for p in model.parameters() if p.requires_grad):,}')

    # Train model
    print('\nStarting training...')
    train_losses, val_losses, train_accs, val_accs = train_model(
        model, train_loader, val_loader, num_epochs, learning_rate
    )

    # Plot training history
    plot_training_history(train_losses, val_losses, train_accs, val_accs)

    # Load best model for evaluation
    model.load_state_dict(torch.load('best_ai_real_classifier.pth'))

    # Evaluate on test set
    print('\nEvaluating on test set...')
    # test_accuracy, predictions, labels = evaluate_model(model, test_loader)
    test_accuracy, auc_score, predictions, labels, probabilities = evaluate_model(model, test_loader)

    optimal_threshold, roc_auc, pr_auc = plot_detailed_auc_analysis(labels, probabilities)

    print(f'\nFinal Results:')
    print(f'Test Accuracy: {test_accuracy:.4f}')
    print(f'ROC AUC: {roc_auc:.4f}')
    print(f'PR AUC: {pr_auc:.4f}')
    print(f'Optimal Threshold: {optimal_threshold:.4f}')

    return model, test_accuracy, auc_score

if __name__ == '__main__':
    main()

# Additional utility functions for data exploration
def analyze_dataset_balance(image_paths, labels):
    """Analyze the balance of the dataset"""
    ai_count = sum(1 for label in labels if label == 0)
    real_count = sum(1 for label in labels if label == 1)
    total = len(labels)

    print(f"Dataset Analysis:")
    print(f"AI Generated: {ai_count} ({ai_count/total*100:.1f}%)")
    print(f"Real Images: {real_count} ({real_count/total*100:.1f}%)")
    print(f"Total: {total}")
    print(f"Balance Ratio (AI:Real): {ai_count/real_count:.2f}:1")

def save_data_splits(train_paths, train_labels, val_paths, val_labels, test_paths, test_labels,
                     save_dir='data_splits'):
    """Save the data splits to text files for reproducibility"""
    import os

    os.makedirs(save_dir, exist_ok=True)

    # Save training split
    with open(os.path.join(save_dir, 'train_split.txt'), 'w') as f:
        for path, label in zip(train_paths, train_labels):
            f.write(f"{path},{label}\n")

    # Save validation split
    with open(os.path.join(save_dir, 'val_split.txt'), 'w') as f:
        for path, label in zip(val_paths, val_labels):
            f.write(f"{path},{label}\n")

    # Save test split
    with open(os.path.join(save_dir, 'test_split.txt'), 'w') as f:
        for path, label in zip(test_paths, test_labels):
            f.write(f"{path},{label}\n")

    print(f"Data splits saved to {save_dir}/")

def load_data_splits(save_dir='data_splits'):
    """Load previously saved data splits"""
    train_paths, train_labels = [], []
    val_paths, val_labels = [], []
    test_paths, test_labels = [], []

    # Load training split
    with open(os.path.join(save_dir, 'train_split.txt'), 'r') as f:
        for line in f:
            path, label = line.strip().split(',')
            train_paths.append(path)
            train_labels.append(int(label))

    # Load validation split
    with open(os.path.join(save_dir, 'val_split.txt'), 'r') as f:
        for line in f:
            path, label = line.strip().split(',')
            val_paths.append(path)
            val_labels.append(int(label))

    # Load test split
    with open(os.path.join(save_dir, 'test_split.txt'), 'r') as f:
        for line in f:
            path, label = line.strip().split(',')
            test_paths.append(path)
            test_labels.append(int(label))

    print(f"Data splits loaded from {save_dir}/")
    return train_paths, train_labels, val_paths, val_labels, test_paths, test_labels

# Example usage for inference on new images
def predict_single_image(model_path, image_path):
    """Predict whether a single image is AI-generated or real"""

    device =  get_device()

    # Load model
    model = AIRealClassifier(num_classes=2, pretrained=False)
    model.load_state_dict(torch.load(model_path, map_location=device))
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

    print(f'Prediction: {predicted_class}')
    print(f'Confidence: {confidence:.4f}')

    return predicted_class, confidence

def predict_batch_images(model_path, image_folder, batch_size=32):
    """Predict on a batch of images in a folder"""

    device =  get_device()

# Load model
    model = AIRealClassifier(num_classes=2, pretrained=False)
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.to(device)
    model.eval()

    # Get all image paths
    image_extensions = ('.jpg')
    image_paths = []
    for filename in os.listdir(image_folder):
        if filename.lower().endswith(image_extensions):
            image_paths.append(os.path.join(image_folder, filename))

    if not image_paths:
        print("No images found in the specified folder.")
        return []

    # Create dataset and dataloader
    _, val_transform = get_transforms()
    dummy_labels = [0] * len(image_paths)  # Dummy labels for dataset
    dataset = AIRealDataset(image_paths, dummy_labels, transform=val_transform)
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=4)

    # Make predictions
    all_predictions = []
    all_probabilities = []

    with torch.no_grad():
        for images, _ in tqdm(dataloader, desc='Predicting'):
            images = images.to(device)
            outputs = model(images)
            probabilities = torch.softmax(outputs, dim=1)
            _, predicted = torch.max(outputs, 1)

            all_predictions.extend(predicted.cpu().numpy())
            all_probabilities.extend(probabilities.cpu().numpy())

    # Format results
    class_names = ['AI Generated', 'Real']
    results = []

    for i, (path, pred, prob) in enumerate(zip(image_paths, all_predictions, all_probabilities)):
        filename = os.path.basename(path)
        predicted_class = class_names[pred]
        confidence = prob[pred]

        results.append({
            'filename': filename,
            'path': path,
            'prediction': predicted_class,
            'confidence': confidence,
            'ai_probability': prob[0],
            'real_probability': prob[1]
        })

    return results

# Enhanced main function with data split saving option
def main_with_split_saving():
    """Main function that also saves data splits for reproducibility"""

    # Set random seeds for reproducibility
    torch.manual_seed(42)
    np.random.seed(42)
    random.seed(42)

    # Hyperparameters
    batch_size = 32
    num_epochs = 15
    learning_rate = 0.001

    # Data path - your main data directory containing 'ai_generated' and 'real' folders
    data_dir = 'data'  # Adjust this path to your data directory

    # Split ratios (must sum to 1.0)
    train_ratio = 0.7   # 70% for training
    val_ratio = 0.15    # 15% for validation
    test_ratio = 0.15   # 15% for testing

    print("Loading and splitting data...")
    train_paths, train_labels, val_paths, val_labels, test_paths, test_labels = load_and_split_data(
        data_dir, train_ratio, val_ratio, test_ratio, random_seed=42
    )

    # Save data splits for reproducibility
    save_data_splits(train_paths, train_labels, val_paths, val_labels, test_paths, test_labels)

    # Analyze dataset balance
    print("\nTraining set:")
    analyze_dataset_balance(train_paths, train_labels)
    print("\nValidation set:")
    analyze_dataset_balance(val_paths, val_labels)
    print("\nTest set:")
    analyze_dataset_balance(test_paths, test_labels)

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
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=4)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=4)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False, num_workers=4)

    # Create model
    model = AIRealClassifier(num_classes=2, pretrained=True)
    device =  get_device()


    print(f'\nUsing device: {device}')
    print(f'Model parameters: {sum(p.numel() for p in model.parameters() if p.requires_grad):,}')

    # Train model
    print('\nStarting training...')
    train_losses, val_losses, train_accs, val_accs = train_model(
        model, train_loader, val_loader, num_epochs, learning_rate
    )

    # Plot training history
    plot_training_history(train_losses, val_losses, train_accs, val_accs)

    # Load best model for evaluation
    model.load_state_dict(torch.load('best_ai_real_classifier.pth'))

    # Evaluate on test set
    print('\nEvaluating on test set...')
    test_accuracy, predictions, labels = evaluate_model(model, test_loader)

    print(f'\nFinal Test Accuracy: {test_accuracy:.4f}')

    return model, test_accuracy