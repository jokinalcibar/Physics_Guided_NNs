#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on 9/10/24 at 17:17:33

@author: jalcibar
"""

# Callback-like functionality
class CustomCallbacks:
    def __init__(self, model, optimizer, check_path):
        self.model = model
        self.optimizer = optimizer
        self.check_path = check_path
        self.best_loss = float('inf')
        self.patience_counter = 0
        self.best_weights = None
        self.epochs_without_improvement = 0

    def model_checkpoint(self, epoch, loss):
        if loss < self.best_loss:
            self.best_loss = loss
            self.best_weights = self.model.get_weights()
            self.model.save_weights(self.check_path)
            print(f"\nEpoch {epoch+1}: New best model saved with loss: {loss:.4f}")

    def reduce_lr_on_plateau(self, loss):
        if loss < self.best_loss - 1e-9:
            self.patience_counter = 0
        else:
            self.patience_counter += 1

        if self.patience_counter >= 200:
            new_lr = max(self.optimizer.learning_rate * 0.5, 1e-5)
            if new_lr != self.optimizer.learning_rate:
                self.optimizer.learning_rate.assign(new_lr)
                print(f"\nReducing learning rate to {new_lr}")
            self.patience_counter = 0

    def early_stopping(self, epoch, loss):
        if loss < self.best_loss - 1e-9:
            self.epochs_without_improvement = 0
        else:
            self.epochs_without_improvement += 1

        if self.epochs_without_improvement >= 1500:
            print(f"\nEarly stopping triggered at epoch {epoch+1}")
            return True
        return False