"""Value-network regression on replay memory (port of crowd_nav/utils/trainer.py;
torch.autograd.Variable dropped, gradient clipping added — this repo's reward scale is
~10x the original CrowdNav's, and the classic learning rates diverge without it)."""

import logging

import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader

log = logging.getLogger(__name__)


class Trainer:
    def __init__(self, model, memory, device, batch_size, max_grad_norm=10.0):
        self.model = model
        self.device = device
        self.criterion = nn.MSELoss().to(device)
        self.memory = memory
        self.data_loader = None
        self.batch_size = batch_size
        self.max_grad_norm = max_grad_norm
        self.optimizer = None

    def set_learning_rate(self, learning_rate):
        log.info("current learning rate: %f", learning_rate)
        self.optimizer = optim.SGD(self.model.parameters(), lr=learning_rate, momentum=0.9)

    def optimize_epoch(self, num_epochs, on_epoch=None):
        if self.optimizer is None:
            raise ValueError("learning rate is not set")
        if self.data_loader is None:
            self.data_loader = DataLoader(self.memory, self.batch_size, shuffle=True)
        average_epoch_loss = 0
        for epoch in range(num_epochs):
            epoch_loss = 0
            for inputs, values in self.data_loader:
                self.optimizer.zero_grad()
                outputs = self.model(inputs)
                loss = self.criterion(outputs, values)
                loss.backward()
                nn.utils.clip_grad_norm_(self.model.parameters(), self.max_grad_norm)
                self.optimizer.step()
                epoch_loss += loss.data.item()

            average_epoch_loss = epoch_loss / len(self.memory)
            log.debug("average loss in epoch %d: %.2E", epoch, average_epoch_loss)
            if on_epoch is not None:
                on_epoch(epoch, average_epoch_loss)

        return average_epoch_loss

    def optimize_batch(self, num_batches):
        if self.optimizer is None:
            raise ValueError("learning rate is not set")
        if self.data_loader is None:
            self.data_loader = DataLoader(self.memory, self.batch_size, shuffle=True)
        losses = 0
        for _ in range(num_batches):
            inputs, values = next(iter(self.data_loader))
            self.optimizer.zero_grad()
            outputs = self.model(inputs)
            loss = self.criterion(outputs, values)
            loss.backward()
            nn.utils.clip_grad_norm_(self.model.parameters(), self.max_grad_norm)
            self.optimizer.step()
            losses += loss.data.item()

        return losses / num_batches
