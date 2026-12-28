from __future__ import annotations

import math
from typing import TYPE_CHECKING

import torch
from torch import Tensor, nn
from torch.nn.functional import softplus

from emperor.layers._composition.recurrent.runtime.projection import RecurrentProjection
from emperor.nn import Module

if TYPE_CHECKING:
    from emperor.config import ConfigBase
    from emperor.layers._composition.recurrent.variants.evolving_graph.config import (
        EvolvingGraphRecurrentConfig,
    )


class EdgeAddresses(Module):
    """Sharpen legal target masses, keeping padded source rows exactly zero."""

    def __init__(self, template: ConfigBase | None, dim: int, epsilon: float) -> None:
        super().__init__()
        self.temperature = RecurrentProjection(template, dim, 1)
        self.epsilon = epsilon

    @staticmethod
    def positive(logits: Tensor) -> Tensor:
        # The paper shifts the input so zero logits yield a factor of one.
        return softplus(logits + math.log(math.expm1(1.0)))

    @staticmethod
    def normalize(scores: Tensor, allowed: Tensor) -> Tensor:
        masked = scores.masked_fill(~allowed, -torch.inf)
        safe = masked.masked_fill(~allowed.any(-1, keepdim=True), 0)
        return safe.softmax(-1).masked_fill(~allowed, 0)

    def log_mass(self, probabilities: Tensor) -> Tensor:
        return probabilities.clamp_min(self.epsilon).log()

    def forward(self, addresses: Tensor, edges: Tensor, allowed: Tensor) -> Tensor:
        scale = self.positive(self.temperature(edges).to(addresses.dtype))
        return self.normalize(scale * self.log_mass(addresses), allowed.unsqueeze(2))


class EdgeReferral(Module):
    """Each outgoing slot attends jointly to an intermediate node and one of its edges."""

    def __init__(self, config: EvolvingGraphRecurrentConfig, width: int) -> None:
        super().__init__()
        dim = config.edge_dim
        slots = config.edge_slots
        self.axes = (slots, dim)
        self.scale = dim**-0.5
        role = config.referral_config
        self.sharpen = EdgeAddresses(role, dim, config.address_epsilon)
        self.node_query = RecurrentProjection(role, width, slots * dim)
        self.factors = RecurrentProjection(role, width, slots * 3)
        self.first_key = RecurrentProjection(role, dim, slots * dim)
        self.first_value = RecurrentProjection(role, dim, slots * dim)
        self.intermediate_key = RecurrentProjection(role, width, slots * dim)
        self.intermediate_value = RecurrentProjection(role, width, slots * dim)
        self.second_key = RecurrentProjection(role, dim, slots * dim)
        self.second_value = RecurrentProjection(role, dim, slots * dim)
        self.output = RecurrentProjection(role, dim, dim)
        self.edge_model = (
            nn.Sequential(nn.Linear(dim, dim), nn.SiLU(), nn.Linear(dim, dim))
            if config.edge_model_config is None
            else RecurrentProjection(config.edge_model_config, dim, dim)
        )

    def _weights(
        self, nodes: Tensor, edges: Tensor, addresses: Tensor, allowed: Tensor
    ) -> tuple[Tensor, Tensor]:
        # i and j are source and intermediate nodes. h is the output slot,
        # a indexes a previous outgoing slot of either i or j.
        precision = addresses.dtype
        query = (
            self.node_query(nodes).unflatten(-1, self.axes).to(precision) * self.scale
        )
        first = self.first_key(edges).unflatten(-1, self.axes).to(precision)
        source_weights = torch.einsum("bihd,biahd->biha", query, first).softmax(-1)
        log_mass = self.sharpen.log_mass(source_weights @ addresses)
        intermediate = (
            self.intermediate_key(nodes).unflatten(-1, self.axes).to(precision)
        )
        node_score = torch.einsum("bihd,bjhd->bihj", query, intermediate)
        second = self.second_key(edges).unflatten(-1, self.axes).to(precision)
        edge_score = torch.einsum("bihd,bjahd->bihja", query, second)
        factors = self.factors(nodes).unflatten(-1, (self.axes[0], 3)).to(precision)
        mass_temp, node_temp, edge_temp = self.sharpen.positive(factors).chunk(
            3, dim=-1
        )
        scores = (mass_temp * log_mass + node_temp * node_score).unsqueeze(-1)
        scores = scores + edge_temp.unsqueeze(-1) * edge_score
        legal = allowed[:, :, None, :, None].expand_as(scores)
        joint = self.sharpen.normalize(scores.flatten(-2), legal.flatten(-2))
        return source_weights, joint.reshape_as(scores)

    def _update_features(
        self, nodes: Tensor, edges: Tensor, source_weights: Tensor, joint: Tensor
    ) -> Tensor:
        first = self.first_value(edges).unflatten(-1, self.axes).to(joint.dtype)
        intermediate = (
            self.intermediate_value(nodes).unflatten(-1, self.axes).to(joint.dtype)
        )
        second = self.second_value(edges).unflatten(-1, self.axes).to(joint.dtype)
        mixture = (
            torch.einsum("biha,biahd->bihd", source_weights, first)
            + torch.einsum("bihj,bjhd->bihd", joint.sum(-1), intermediate)
            + torch.einsum("bihja,bjahd->bihd", joint, second)
        )
        updated = edges + self.output(mixture.to(edges.dtype))
        return updated + self.edge_model(updated)

    def forward(
        self, nodes: Tensor, edges: Tensor, addresses: Tensor, allowed: Tensor
    ) -> tuple[Tensor, Tensor]:
        previous = self.sharpen(addresses, edges, allowed)
        source_weights, joint = self._weights(nodes, edges, previous, allowed)
        # One matrix product over the joint (node, slot) axis composes both hops.
        targets = torch.bmm(joint.flatten(1, 2).flatten(-2), previous.flatten(1, 2))
        updated = self._update_features(nodes, edges, source_weights, joint)
        updated = updated.masked_fill(~allowed.any(-1)[:, :, None, None], 0)
        return updated, targets.reshape_as(previous)


class EdgeAugmentedAttention(Module):
    """A node's content logits and mixed edge addresses jointly weight its messages."""

    def __init__(self, config: EvolvingGraphRecurrentConfig, width: int) -> None:
        super().__init__()
        dim = config.edge_dim
        role = config.message_config
        self.scale = dim**-0.5
        self.sharpen = EdgeAddresses(role, dim, config.address_epsilon)
        self.node_query = RecurrentProjection(role, width, dim)
        self.node_key = RecurrentProjection(role, width, dim)
        self.edge_key = RecurrentProjection(role, dim, dim)
        self.factors = RecurrentProjection(role, width, 2)
        self.node_value = RecurrentProjection(role, width, width)

    def forward(
        self, nodes: Tensor, edges: Tensor, addresses: Tensor, allowed: Tensor
    ) -> tuple[Tensor, Tensor]:
        addresses = self.sharpen(addresses, edges, allowed)
        precision = addresses.dtype
        query = self.node_query(nodes).to(precision) * self.scale
        keys = self.edge_key(edges).to(precision)
        mixture = torch.einsum("bid,biad->bia", query, keys).softmax(-1)
        mass = torch.einsum("bia,biaj->bij", mixture, addresses)
        content = query @ self.node_key(nodes).to(precision).transpose(1, 2)
        factors = self.sharpen.positive(self.factors(nodes).to(precision))
        mass_temp, node_temp = factors.chunk(2, dim=-1)
        scores = mass_temp * self.sharpen.log_mass(mass) + node_temp * content
        weights = self.sharpen.normalize(scores, allowed)
        message = weights @ self.node_value(nodes).to(precision)
        return nodes + message.to(nodes.dtype), addresses
