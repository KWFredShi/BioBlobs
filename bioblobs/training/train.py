from tqdm import tqdm
import torch
import torch.nn as nn
import pytorch_lightning as pl
from omegaconf import DictConfig
from loguru import logger
from bioblobs_framework import BioBlobsFramework
from .lr_schedule import get_cosine_schedule_with_warmup


def train_epoch(framework, dataloader, optimizer, device):
    """
    Train framework for one epoch on the classification task.
    
    Args:
        framework: BioBlobsFramework instance
        dataloader: Training dataloader
        optimizer: Optimizer
        device: Device (CPU or CUDA)
        
    Returns:
        avg_loss: Average loss over the epoch
        avg_acc: Average accuracy over the epoch
    """
    framework.train()
    
    total_loss = 0.0
    total_correct = 0
    total_samples = 0
    
    progress_bar = tqdm(dataloader, desc="Training")
    
    for batch in progress_bar:
        batch = batch.to(device)
        
        # Forward pass
        logits, extra = framework(batch)
        
        # Compute loss
        loss = framework.compute_cross_entropy_loss(logits, batch.y)
        
        # Backward pass
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        
        # Statistics
        batch_size = batch.y.size(0)
        total_loss += loss.item() * batch_size
        
        pred = torch.argmax(logits, dim=1)
        total_correct += (pred == batch.y).sum().item()
        total_samples += batch_size
        
        # Update progress bar
        current_acc = total_correct / total_samples
        progress_bar.set_postfix({
            'loss': f'{total_loss/total_samples:.4f}',
            'acc': f'{current_acc:.4f}'
        })
    
    avg_loss = total_loss / total_samples
    avg_acc = total_correct / total_samples
    
    logger.debug("Training epoch complete: loss={:.4f}, acc={:.4f}", avg_loss, avg_acc)
    
    return avg_loss, avg_acc



def evaluate(framework, dataloader, device):
    """
    Evaluate framework on validation or test set.
    
    Args:
        framework: BioBlobsFramework instance
        dataloader: Validation/test dataloader
        device: Device (CPU or CUDA)
        
    Returns:
        avg_loss: Average loss
        avg_acc: Average accuracy
    """
    framework.eval()
    
    total_loss = 0.0
    total_correct = 0
    total_samples = 0
    
    progress_bar = tqdm(dataloader, desc="Evaluating")
    
    with torch.no_grad():
        for batch in progress_bar:
            batch = batch.to(device)
            
            # Forward pass
            logits, extra = framework(batch)
            
            # Compute loss
            loss = framework.compute_cross_entropy_loss(logits, batch.y)
            
            # Statistics
            batch_size = batch.y.size(0)
            total_loss += loss.item() * batch_size
            
            pred = torch.argmax(logits, dim=1)
            total_correct += (pred == batch.y).sum().item()
            total_samples += batch_size
            
            # Update progress bar
            current_acc = total_correct / total_samples
            progress_bar.set_postfix({
                'loss': f'{total_loss/total_samples:.4f}',
                'acc': f'{current_acc:.4f}'
            })
    
    avg_loss = total_loss / total_samples
    avg_acc = total_correct / total_samples
    
    logger.debug("Evaluation complete: loss={:.4f}, acc={:.4f}", avg_loss, avg_acc)
    
    return avg_loss, avg_acc


class BioBlobsLightningModule(pl.LightningModule):
    """
    Unified PyTorch Lightning module for BioBlobs training.
    
    Works with all model variants (baseline, partitioner, codebook) through Hydra configuration.
    Supports task-specific metrics and losses defined in config files.
    """
    
    def __init__(self, cfg: DictConfig, num_classes: int):
        """
        Initialize the Lightning module.
        
        Args:
            cfg: Hydra configuration with keys:
                - encoders: Encoder configuration
                - partitioners: Partitioner configuration (with 'enabled' flag)
                - codebooks: Codebook configuration (with 'enabled' flag)
                - decoders: Decoder configuration
                - training: Training hyperparameters (lr, epochs, etc.)
                - tasks: Task configuration (metrics, loss type)
            num_classes: Number of output classes
        """
        super().__init__()
        self.save_hyperparameters()
        
        # Store configuration
        self.cfg = cfg
        self.num_classes = num_classes
        
        # Create framework (handles all model variants)
        self.model = BioBlobsFramework(cfg, num_classes)
        
        # Loss function (currently only cross-entropy for multi-class)
        self.criterion = nn.CrossEntropyLoss()
        
        # Metrics from task config
        self.metrics = cfg.tasks.get('metrics', ['accuracy'])
        
        # Check which components are enabled
        self.has_partitioner = cfg.partitioners.get('enabled', False)
        self.has_codebook = cfg.codebooks.get('enabled', False)
    
    def forward(self, batch):
        """
        Forward pass through the model.
        
        Args:
            batch: PyTorch Geometric Batch object
            
        Returns:
            logits: Classification logits [batch_size, num_classes]
            extra: Dict with auxiliary outputs
        """
        return self.model(batch)
    
    def training_step(self, batch, batch_idx):
        """
        Training step.
        
        Args:
            batch: PyTorch Geometric Batch object
            batch_idx: Batch index
            
        Returns:
            loss: Total training loss
        """
        # Forward pass
        logits, extra = self(batch)
        
        # Compute classification loss
        loss = self.model.compute_cross_entropy_loss(logits, batch.y)
        
        # Add partitioner losses if enabled (placeholder for now)
        if self.has_partitioner:
            partitioner_loss = self._compute_partitioner_loss(extra)
            if partitioner_loss is not None:
                loss = loss + partitioner_loss
        
        # Compute metrics
        batch_size = batch.y.size(0)
        if 'accuracy' in self.metrics:
            acc = self._compute_accuracy(logits, batch.y)
            self.log('train_acc', acc, on_step=True, on_epoch=True, batch_size=batch_size, prog_bar=True)
        
        # Log loss
        self.log('train_loss', loss, on_step=True, on_epoch=True, batch_size=batch_size, prog_bar=True)
        
        # Log partitioner metrics if enabled
        if self.has_partitioner:
            partitioner_metrics = self._compute_partitioner_metrics(extra)
            if partitioner_metrics is not None:
                for metric_name, metric_value in partitioner_metrics.items():
                    self.log(
                        f'train_{metric_name}',
                        metric_value,
                        on_step=True,
                        on_epoch=True,
                        batch_size=batch_size,
                    )
        return loss
    
    def validation_step(self, batch, batch_idx):
        """
        Validation step.
        
        Args:
            batch: PyTorch Geometric Batch object
            batch_idx: Batch index
            
        Returns:
            loss: Validation loss
        """
        # Forward pass
        logits, extra = self(batch)
        
        # Compute classification loss
        loss = self.model.compute_cross_entropy_loss(logits, batch.y)
        
        # Add partitioner losses if enabled (placeholder for now)
        if self.has_partitioner:
            partitioner_loss = self._compute_partitioner_loss(extra)
            if partitioner_loss is not None:
                loss = loss + partitioner_loss
        
        # Compute metrics
        batch_size = batch.y.size(0)
        if 'accuracy' in self.metrics:
            acc = self._compute_accuracy(logits, batch.y)
            self.log('val_acc', acc, on_step=False, on_epoch=True, batch_size=batch_size, prog_bar=True)
        
        # Log loss
        self.log('val_loss', loss, on_step=False, on_epoch=True, batch_size=batch_size, prog_bar=True)
        
        # Log partitioner metrics if enabled
        if self.has_partitioner:
            partitioner_metrics = self._compute_partitioner_metrics(extra)
            if partitioner_metrics is not None:
                for metric_name, metric_value in partitioner_metrics.items():
                    self.log(f'val_{metric_name}', metric_value, on_step=False, on_epoch=True, batch_size=batch_size)
        
        return loss
    
    def test_step(self, batch, batch_idx):
        """
        Test step.
        
        Args:
            batch: PyTorch Geometric Batch object
            batch_idx: Batch index
            
        Returns:
            loss: Test loss
        """
        # Forward pass
        logits, extra = self(batch)
        
        # Compute classification loss
        loss = self.model.compute_cross_entropy_loss(logits, batch.y)
        
        # Add partitioner losses if enabled (placeholder for now)
        if self.has_partitioner:
            partitioner_loss = self._compute_partitioner_loss(extra)
            if partitioner_loss is not None:
                loss = loss + partitioner_loss
        
        # Compute metrics
        batch_size = batch.y.size(0)
        if 'accuracy' in self.metrics:
            acc = self._compute_accuracy(logits, batch.y)
            self.log('test_acc', acc, on_step=False, on_epoch=True, batch_size=batch_size)
        
        # Log loss
        self.log('test_loss', loss, on_step=False, on_epoch=True, batch_size=batch_size)
        
        # Log partitioner metrics if enabled
        if self.has_partitioner:
            partitioner_metrics = self._compute_partitioner_metrics(extra)
            if partitioner_metrics is not None:
                for metric_name, metric_value in partitioner_metrics.items():
                    self.log(f'test_{metric_name}', metric_value, on_step=False, on_epoch=True, batch_size=batch_size)
        
        return loss
    
    def configure_optimizers(self):
        """
        Configure optimizer and learning rate scheduler.
        
        Returns:
            Optimizer or dict with optimizer and scheduler
        """
        # Get optimizer hyperparameters from config
        lr = self.cfg.training.get('lr', 1e-3)
        weight_decay = self.cfg.training.get('weight_decay', 0.0)
        
        # Create optimizer (Adam by default)
        optimizer = torch.optim.Adam(
            self.model.parameters(),
            lr=lr,
            weight_decay=weight_decay,
        )
        
        # Setup learning rate scheduler if enabled
        if self.cfg.training.get('use_cosine_schedule', False):
            warmup_epochs = self.cfg.training.get('warmup_epochs', 0)
            max_epochs = self.cfg.training.get('epochs', 100)
            
            scheduler = get_cosine_schedule_with_warmup(
                optimizer,
                warmup_epochs=warmup_epochs,
                max_epochs=max_epochs
            )
            
            return {
                'optimizer': optimizer,
                'lr_scheduler': {
                    'scheduler': scheduler,
                    'interval': 'epoch',
                    'frequency': 1,
                }
            }
        
        return optimizer
    
    def _compute_accuracy(self, logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        """
        Compute classification accuracy.
        
        Args:
            logits: Model predictions [batch_size, num_classes]
            labels: Ground truth labels [batch_size]
            
        Returns:
            accuracy: Accuracy value
        """
        pred = torch.argmax(logits, dim=1)
        acc = (pred == labels).float().mean()
        return acc
    
    def _compute_partitioner_loss(self, extra: dict) -> torch.Tensor:
        return extra.get('partitioner_loss')
    
    def _compute_partitioner_metrics(self, extra: dict) -> dict:
        return extra.get('partitioner_metrics')
