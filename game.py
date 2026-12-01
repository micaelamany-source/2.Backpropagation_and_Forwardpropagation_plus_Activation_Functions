import math
import random
import pygame
import pygame.gfxdraw
import sys
from dataclasses import dataclass
from copy import deepcopy
import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure

# ---------------------------
# Config
# ---------------------------
WIDTH, HEIGHT = 1280, 760
FPS = 60
BG = (12, 14, 18)
CARD = (22, 26, 32)
CARD_EDGE = (58, 66, 78)
WHITE = (235, 235, 235)
GRAY = (155, 165, 180)
ACCENT = (90, 170, 255)
ACCENT_DARK = (50, 90, 150)
ACCENT_GLOW = (120, 200, 255)

POS_COLOR = (80, 200, 120)
NEG_COLOR = (220, 80, 80)
ZERO_COLOR = (90, 90, 90)

INPUT_COLOR = (120, 180, 255)
HIDDEN_COLOR = (240, 200, 90)
OUTPUT_COLOR = (180, 120, 240)

COLD = (60, 120, 220)
HOT = (240, 120, 90)

# ---------------------------
# Utility
# ---------------------------

def clamp(x, lo, hi):
    return max(lo, min(hi, x))


def lerp(a, b, t):
    return a + (b - a) * t


def mix_color(c1, c2, t):
    return (
        int(lerp(c1[0], c2[0], t)),
        int(lerp(c1[1], c2[1], t)),
        int(lerp(c1[2], c2[2], t)),
    )


def weight_to_color(w, scale=2.0):
    t = clamp(abs(w) / scale, 0.0, 1.0)
    if w > 0:
        return mix_color(ZERO_COLOR, POS_COLOR, t)
    if w < 0:
        return mix_color(ZERO_COLOR, NEG_COLOR, t)
    return ZERO_COLOR


def weight_to_thickness(w, min_t=1, max_t=6, scale=2.0):
    t = clamp(abs(w) / scale, 0.0, 1.0)
    return int(lerp(min_t, max_t, t))


def point_line_distance(px, py, x1, y1, x2, y2):
    dx = x2 - x1
    dy = y2 - y1
    if dx == 0 and dy == 0:
        return math.hypot(px - x1, py - y1)
    t = ((px - x1) * dx + (py - y1) * dy) / (dx * dx + dy * dy)
    t = clamp(t, 0.0, 1.0)
    cx = x1 + t * dx
    cy = y1 + t * dy
    return math.hypot(px - cx, py - cy)


def draw_gradient_rect(screen, rect, top_color, bottom_color, border_radius=12):
    surf = pygame.Surface((rect.w, rect.h), pygame.SRCALPHA)
    for y in range(rect.h):
        t = y / max(1, rect.h - 1)
        color = mix_color(top_color, bottom_color, t)
        pygame.draw.line(surf, color, (0, y), (rect.w, y))
    screen.blit(surf, (rect.x, rect.y))
    pygame.draw.rect(screen, CARD_EDGE, rect, 2, border_radius=border_radius)


def draw_card(screen, rect, title, font, small):
    shadow = pygame.Rect(rect.x + 4, rect.y + 4, rect.w, rect.h)
    pygame.draw.rect(screen, (8, 10, 14), shadow, border_radius=12)
    draw_gradient_rect(screen, rect, (24, 28, 36), (18, 22, 28), border_radius=12)
    header = pygame.Rect(rect.x, rect.y, rect.w, 32)
    pygame.draw.rect(screen, (30, 36, 44), header, border_radius=12)
    if title:
        label = font.render(title, True, WHITE)
        screen.blit(label, (rect.x + 12, rect.y + 6))


def draw_status_bar(screen, font, mode, dataset, activation, minimal_mode=False):
    bar = pygame.Rect(0, 0, WIDTH, 36)
    pygame.draw.rect(screen, (18, 22, 28), bar)
    pygame.draw.line(screen, (36, 42, 52), (0, 35), (WIDTH, 35), 1)
    mini = '  |  Minimal: ON (M)' if minimal_mode else '  |  Minimal: OFF (M)'
    text = f'Neural Network Visual Lab  |  Mode: {mode}  |  Dataset: {dataset}  |  Activation: {activation}{mini}'
    screen.blit(font.render(text, True, WHITE), (16, 8))


# ---------------------------
# Activation functions
# ---------------------------

def sigmoid(x):
    return 1.0 / (1.0 + math.exp(-x))


def dsigmoid(y):
    return y * (1.0 - y)


def tanh(x):
    return math.tanh(x)


def dtanh(y):
    return 1.0 - y * y


def relu(x):
    return max(0.0, x)


def drelu(x):
    return 1.0 if x > 0 else 0.0


# ---------------------------
# Data generation (regression)
# ---------------------------

def make_dataset(name, n=400, seed=0):
    rng = random.Random(seed)
    X = []
    y = []

    if name == 'sin':
        for _ in range(n):
            x1 = rng.random()
            x2 = rng.random()
            s = math.sin(2 * math.pi * (0.5 * x1 + 0.5 * x2))
            t = (s + 1) / 2
            X.append([x1, x2])
            y.append([t])
    elif name == 'cos':
        for _ in range(n):
            x1 = rng.random()
            x2 = rng.random()
            c = math.cos(2 * math.pi * (0.5 * x1 + 0.5 * x2))
            t = (c + 1) / 2
            X.append([x1, x2])
            y.append([t])
    elif name == 'linear':
        for _ in range(n):
            x1 = rng.random()
            x2 = rng.random()
            t = clamp(0.6 * x1 + 0.4 * x2, 0.0, 1.0)
            X.append([x1, x2])
            y.append([t])
    else:
        raise ValueError('Unknown dataset')

    return X, y


# ---------------------------
# Node class
# ---------------------------
@dataclass
class Node:
    x: int
    y: int
    node_type: str
    tx: int = 0
    ty: int = 0
    value: float = 0.0

    def color(self):
        if self.node_type == 'input':
            return INPUT_COLOR
        if self.node_type == 'hidden':
            return HIDDEN_COLOR
        return OUTPUT_COLOR


# ---------------------------
# MLP (2 -> H -> 1) or (2 -> H -> H -> 1)
# ---------------------------
class MLP:
    def __init__(self, hidden=3, depth=1, seed=0, activation='tanh'):
        rng = random.Random(seed)
        self.hidden = hidden
        self.depth = depth
        self.activation_name = activation
        self.set_activation(activation)

        self.w1 = [[rng.uniform(-1, 1) for _ in range(2)] for _ in range(hidden)]
        self.b1 = [0.0 for _ in range(hidden)]

        if depth == 2:
            self.w2 = [[rng.uniform(-1, 1) for _ in range(hidden)] for _ in range(hidden)]
            self.b2 = [0.0 for _ in range(hidden)]
            self.w3 = [[rng.uniform(-1, 1) for _ in range(hidden)]]
            self.b3 = [0.0]
        else:
            self.w2 = [[rng.uniform(-1, 1) for _ in range(hidden)]]
            self.b2 = [0.0]
            self.w3 = None
            self.b3 = None

        self.z1 = [0.0 for _ in range(hidden)]
        self.a1 = [0.0 for _ in range(hidden)]
        self.z2 = [0.0 for _ in range(hidden)] if depth == 2 else [0.0]
        self.a2 = [0.0 for _ in range(hidden)] if depth == 2 else [0.0]
        self.z3 = [0.0]
        self.a3 = [0.0]

    def clone_weights(self):
        return deepcopy((self.w1, self.b1, self.w2, self.b2, self.w3, self.b3))

    def restore_weights(self, snapshot):
        self.w1, self.b1, self.w2, self.b2, self.w3, self.b3 = deepcopy(snapshot)

    def set_activation(self, name):
        self.activation_name = name
        if name == 'sigmoid':
            self.act = sigmoid
            self.dact_from_output = dsigmoid
        elif name == 'tanh':
            self.act = tanh
            self.dact_from_output = dtanh
        elif name == 'relu':
            self.act = relu
            self.dact_from_output = None
        else:
            raise ValueError('Unknown activation')

    def _apply_act(self, z):
        return relu(z) if self.activation_name == 'relu' else self.act(z)

    def _dact(self, z, a):
        if self.activation_name == 'relu':
            return drelu(z)
        return self.dact_from_output(a)

    def forward(self, x):
        self.last_input = x
        for i in range(self.hidden):
            self.z1[i] = self.w1[i][0] * x[0] + self.w1[i][1] * x[1] + self.b1[i]
            self.a1[i] = self._apply_act(self.z1[i])

        if self.depth == 2:
            for i in range(self.hidden):
                self.z2[i] = sum(self.w2[i][j] * self.a1[j] for j in range(self.hidden)) + self.b2[i]
                self.a2[i] = self._apply_act(self.z2[i])
            self.z3[0] = sum(self.w3[0][i] * self.a2[i] for i in range(self.hidden)) + self.b3[0]
            self.a3[0] = self.z3[0]
            return self.a3[0]
        else:
            self.z2[0] = sum(self.w2[0][i] * self.a1[i] for i in range(self.hidden)) + self.b2[0]
            self.a2[0] = self.z2[0]
            return self.a2[0]

    def predict(self, x):
        a1 = []
        for i in range(self.hidden):
            z1 = self.w1[i][0] * x[0] + self.w1[i][1] * x[1] + self.b1[i]
            a1.append(self._apply_act(z1))

        if self.depth == 2:
            a2 = []
            for i in range(self.hidden):
                z2 = sum(self.w2[i][j] * a1[j] for j in range(self.hidden)) + self.b2[i]
                a2.append(self._apply_act(z2))
            z3 = sum(self.w3[0][i] * a2[i] for i in range(self.hidden)) + self.b3[0]
            return z3
        else:
            z2 = sum(self.w2[0][i] * a1[i] for i in range(self.hidden)) + self.b2[0]
            return z2

    def backward(self, x, y, lr=0.1):
        y_hat = self.a3[0] if self.depth == 2 else self.a2[0]
        dL_dyhat = 2.0 * (y_hat - y)

        if self.depth == 1:
            dL_dz2 = dL_dyhat
            dL_dw2 = [dL_dz2 * self.a1[i] for i in range(self.hidden)]
            dL_db2 = dL_dz2

            dL_da1 = [dL_dz2 * self.w2[0][i] for i in range(self.hidden)]
            dL_dz1 = [dL_da1[i] * self._dact(self.z1[i], self.a1[i]) for i in range(self.hidden)]

            for i in range(self.hidden):
                self.w1[i][0] -= lr * dL_dz1[i] * x[0]
                self.w1[i][1] -= lr * dL_dz1[i] * x[1]
                self.b1[i] -= lr * dL_dz1[i]

            for i in range(self.hidden):
                self.w2[0][i] -= lr * dL_dw2[i]
            self.b2[0] -= lr * dL_db2
        else:
            dL_dz3 = dL_dyhat
            dL_dw3 = [dL_dz3 * self.a2[i] for i in range(self.hidden)]
            dL_db3 = dL_dz3

            dL_da2 = [dL_dz3 * self.w3[0][i] for i in range(self.hidden)]
            dL_dz2 = [dL_da2[i] * self._dact(self.z2[i], self.a2[i]) for i in range(self.hidden)]

            dL_dw2 = [[0.0 for _ in range(self.hidden)] for _ in range(self.hidden)]
            for i in range(self.hidden):
                for j in range(self.hidden):
                    dL_dw2[i][j] = dL_dz2[i] * self.a1[j]

            dL_da1 = [0.0 for _ in range(self.hidden)]
            for j in range(self.hidden):
                dL_da1[j] = sum(dL_dz2[i] * self.w2[i][j] for i in range(self.hidden))

            dL_dz1 = [dL_da1[i] * self._dact(self.z1[i], self.a1[i]) for i in range(self.hidden)]

            for i in range(self.hidden):
                for j in range(self.hidden):
                    self.w2[i][j] -= lr * dL_dw2[i][j]
                self.b2[i] -= lr * dL_dz2[i]

            for i in range(self.hidden):
                self.w1[i][0] -= lr * dL_dz1[i] * x[0]
                self.w1[i][1] -= lr * dL_dz1[i] * x[1]
                self.b1[i] -= lr * dL_dz1[i]

            for i in range(self.hidden):
                self.w3[0][i] -= lr * dL_dw3[i]
            self.b3[0] -= lr * dL_db3

        return (y_hat - y) ** 2


# ---------------------------
# UI Widgets
# ---------------------------
class Button:
    def __init__(self, rect, text, on_click):
        self.rect = pygame.Rect(rect)
        self.text = text
        self.on_click = on_click

    def draw(self, screen, font, active=False):
        color = ACCENT if active else (46, 52, 60)
        border = ACCENT_DARK if active else (80, 88, 100)
        pygame.draw.rect(screen, color, self.rect, border_radius=8)
        pygame.draw.rect(screen, border, self.rect, 2, border_radius=8)
        label = font.render(self.text, True, WHITE)
        screen.blit(label, (self.rect.x + 8, self.rect.y + 6))

    def handle_event(self, event):
        if event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
            if self.rect.collidepoint(event.pos):
                self.on_click()


class Slider:
    def __init__(self, x, y, w, label, min_v, max_v, value):
        self.rect = pygame.Rect(x, y, w, 18)
        self.label = label
        self.min_v = min_v
        self.max_v = max_v
        self.value = value
        self.dragging = False

    def draw(self, screen, font):
        pygame.draw.rect(screen, (36, 42, 50), self.rect, border_radius=6)
        t = (self.value - self.min_v) / (self.max_v - self.min_v)
        knob_x = int(self.rect.x + t * self.rect.w)
        pygame.draw.circle(screen, (210, 220, 230), (knob_x, self.rect.centery), 8)
        label = font.render(f'{self.label}: {self.value:.3f}', True, WHITE)
        screen.blit(label, (self.rect.x, self.rect.y - 22))

    def handle_event(self, event):
        if event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
            if self.rect.collidepoint(event.pos):
                self.dragging = True
        if event.type == pygame.MOUSEBUTTONUP and event.button == 1:
            self.dragging = False
        if event.type == pygame.MOUSEMOTION and self.dragging:
            t = clamp((event.pos[0] - self.rect.x) / self.rect.w, 0.0, 1.0)
            self.value = self.min_v + t * (self.max_v - self.min_v)


# ---------------------------
# Visualization
# ---------------------------
class Visualizer:
    def __init__(self):
        self.nodes = []
        self.display_vals = {}

    def build_nodes(self, hidden, depth, net_rect):
        self.nodes = []
        pad_x = 40
        pad_y = 40
        left_x = net_rect.x + pad_x
        right_x = net_rect.x + net_rect.w - pad_x
        mid_x = net_rect.x + net_rect.w // 2
        mid2_x = net_rect.x + int(net_rect.w * 0.7)

        # Input layer (2)
        self.nodes.append(Node(left_x, net_rect.y + pad_y, 'input', left_x, net_rect.y + pad_y))
        self.nodes.append(Node(left_x, net_rect.y + net_rect.h - pad_y, 'input', left_x, net_rect.y + net_rect.h - pad_y))

        # Hidden layers
        available_h = net_rect.h - 2 * pad_y
        spacing = max(1, available_h // max(1, hidden))
        top = net_rect.y + pad_y
        for i in range(hidden):
            y = top + i * spacing
            self.nodes.append(Node(mid_x, y, 'hidden', mid_x, y))

        if depth == 2:
            for i in range(hidden):
                y = top + i * spacing
                self.nodes.append(Node(mid2_x, y, 'hidden', mid2_x, y))

        # Output layer
        self.nodes.append(Node(right_x, net_rect.y + net_rect.h // 2, 'output', right_x, net_rect.y + net_rect.h // 2))

    def edges(self, depth, hidden):
        in_nodes = self.nodes[0:2]
        offset = 2
        hid1 = self.nodes[offset:offset + hidden]
        offset += hidden
        hid2 = []
        if depth == 2:
            hid2 = self.nodes[offset:offset + hidden]
            offset += hidden
        out = self.nodes[-1]

        edges = []
        for i, n_in in enumerate(in_nodes):
            for j, n_h in enumerate(hid1):
                edges.append(('w1', j, i, n_in, n_h))

        if depth == 2:
            for i, n_a in enumerate(hid1):
                for j, n_b in enumerate(hid2):
                    edges.append(('w2', j, i, n_a, n_b))
            for j, n_h in enumerate(hid2):
                edges.append(('w3', 0, j, n_h, out))
        else:
            for j, n_h in enumerate(hid1):
                edges.append(('w2', 0, j, n_h, out))

        return edges

    def bias_handles(self, net, depth, hidden):
        handles = []
        offset = 2
        hid1 = self.nodes[offset:offset + hidden]
        offset += hidden
        for i, n_h in enumerate(hid1):
            handles.append(('b1', i, n_h.x + 32, n_h.y))

        if depth == 2:
            hid2 = self.nodes[offset:offset + hidden]
            offset += hidden
            for i, n_h in enumerate(hid2):
                handles.append(('b2', i, n_h.x + 32, n_h.y))
            out = self.nodes[-1]
            handles.append(('b3', 0, out.x + 32, out.y))
        else:
            out = self.nodes[-1]
            handles.append(('b2', 0, out.x + 32, out.y))

        return handles

    def draw(self, screen, net, font, depth, hidden, show_weights=True, t=0.0):
        # Precompute values for labels
        in_vals = getattr(net, 'last_input', [0.0, 0.0])
        hid1_vals = net.a1[:]
        hid2_vals = net.a2[:] if depth == 2 else []
        out_val = net.a3[0] if depth == 2 else net.a2[0]

        if not hasattr(self, 'glow_buffer'):
            self.glow_buffer = pygame.Surface((WIDTH, HEIGHT), pygame.SRCALPHA)
            self.glow_buffer.fill((0, 0, 0, 0))
        # Fade previous glow for motion blur
        self.glow_buffer.fill((0, 0, 0, 40), special_flags=pygame.BLEND_RGBA_SUB)
        glow_surf = pygame.Surface((WIDTH, HEIGHT), pygame.SRCALPHA)

        for layer, i, j, a, b in self.edges(depth, hidden):
            if layer == 'w1':
                w = net.w1[i][j]
            elif layer == 'w2':
                w = net.w2[i][j]
            else:
                w = net.w3[i][j]
            color = weight_to_color(w)
            thick = weight_to_thickness(w)
            pygame.draw.aaline(screen, color, (a.x, a.y), (b.x, b.y), True)
            if thick > 1:
                pygame.draw.line(screen, color, (a.x, a.y), (b.x, b.y), thick)

            if layer == 'w1':
                src = in_vals[j]
            elif layer == 'w2':
                src = hid1_vals[j]
            else:
                src = hid2_vals[j] if depth == 2 else hid1_vals[j]
            intensity = clamp(abs(src) * abs(w), 0.0, 1.0)
            if intensity > 0.05:
                glow_color = (*ACCENT_GLOW, int(120 * intensity))
                pygame.draw.line(glow_surf, glow_color, (a.x, a.y), (b.x, b.y), thick + 4)

        for idx, node in enumerate(self.nodes):
            # Ease toward target position
            node.x = node.x + (node.tx - node.x) * 0.2
            node.y = node.y + (node.ty - node.y) * 0.2
            off = 2 * math.sin(t + node.x * 0.01)
            # Glow
            pygame.gfxdraw.filled_circle(screen, int(node.x), int(node.y + off), 28, (30, 34, 40))
            pygame.gfxdraw.filled_circle(screen, int(node.x), int(node.y + off), 20, node.color())
            pygame.gfxdraw.aacircle(screen, int(node.x), int(node.y + off), 20, WHITE)
            pygame.gfxdraw.aacircle(screen, int(node.x), int(node.y + off), 28, (30, 34, 40))

            # Value labels
            val = None
            if node.node_type == 'input':
                val = in_vals[0] if idx == 0 else in_vals[1]
            elif node.node_type == 'hidden':
                # Determine which hidden layer
                # Inputs are 0,1
                # Hidden1 starts at 2
                h1_start = 2
                h1_end = 2 + hidden
                if h1_start <= idx < h1_end:
                    val = hid1_vals[idx - h1_start]
                else:
                    h2_start = h1_end
                    val = hid2_vals[idx - h2_start] if (depth == 2 and hid2_vals) else None
            elif node.node_type == 'output':
                val = out_val

            if val is not None:
                # Smooth displayed values
                key = (idx, node.node_type)
                prev = self.display_vals.get(key, val)
                smooth = prev + (val - prev) * 0.15
                self.display_vals[key] = smooth
                label = font.render(f'{smooth:.2f}', True, WHITE)
                screen.blit(label, (node.x - 16, int(node.y + off) - 36))
        # Accumulate and blur glow
        self.glow_buffer.blit(glow_surf, (0, 0))
        screen.blit(self.glow_buffer, (0, 0))

        for layer, i, bx, by in self.bias_handles(net, depth, hidden):
            pygame.draw.rect(screen, (80, 80, 90), (bx - 7, by - 7, 14, 14), border_radius=3)
            pygame.draw.rect(screen, (120, 120, 130), (bx - 7, by - 7, 14, 14), 1, border_radius=3)
            if layer == 'b1':
                val = net.b1[i]
            elif layer == 'b2':
                val = net.b2[i]
            else:
                val = net.b3[i]
            label = font.render(f'{val:.2f}', True, GRAY)
            screen.blit(label, (bx + 8, by - 8))

        if show_weights:
            for layer, i, j, a, b in self.edges(depth, hidden):
                if layer == 'w1':
                    w = net.w1[i][j]
                elif layer == 'w2':
                    w = net.w2[i][j]
                else:
                    w = net.w3[i][j]
                mid = ((a.x + b.x) // 2, (a.y + b.y) // 2)
                label = font.render(f'{w:.2f}', True, GRAY)
                screen.blit(label, (mid[0] - 16, mid[1] - 10))


# ---------------------------
# Matplotlib chart rendering
# ---------------------------

def render_chart_surface(mode, losses, acc_history, net, dataset_name, size, trained_snapshot=None, net_meta=None, show_trained=False, smooth_preds=None):
    w, h = size
    fig = Figure(figsize=(w / 100, h / 100), dpi=100)
    ax = fig.add_subplot(111)

    if mode == 'loss':
        ax.set_title('Loss and R2 (Recent)', fontsize=9)
        ax.set_xlabel('Step', fontsize=8)
        ax.set_ylabel('Loss', fontsize=8)
        ax.grid(True, alpha=0.2)

        if losses:
            window = losses[-200:]
            ax.plot(window, color='#64b5f6', linewidth=1.5, label='Loss')
        if acc_history:
            ax2 = ax.twinx()
            ax2.set_ylabel('R2', fontsize=8)
            ax2.plot(acc_history[-200:], color='#81c784', linewidth=1.2, label='R2')
            ax2.set_ylim(-1, 1)

        ax.legend(loc='upper right', fontsize=7)
    else:
        # Prediction vs target line for x2=0.5
        ax.set_title('Predicted vs Target (x2=0.5)', fontsize=9)
        ax.set_xlabel('x1', fontsize=8)
        ax.set_ylabel('y', fontsize=8)
        ax.grid(True, alpha=0.2)

        xs = np.linspace(0, 1, 160)
        x2 = 0.5
        preds = [net.predict([float(x1), x2]) for x1 in xs]

        if show_trained and trained_snapshot and net_meta:
            tn = MLP(hidden=net_meta['hidden'], depth=net_meta['depth'], seed=0, activation=net_meta['activation'])
            tn.restore_weights(trained_snapshot)
            trained_preds = [tn.predict([float(x1), x2]) for x1 in xs]
        else:
            trained_preds = None

        if dataset_name == 'sin':
            targets = [(math.sin(2 * math.pi * (0.5 * x1 + 0.5 * x2)) + 1) / 2 for x1 in xs]
        elif dataset_name == 'cos':
            targets = [(math.cos(2 * math.pi * (0.5 * x1 + 0.5 * x2)) + 1) / 2 for x1 in xs]
        else:
            targets = [clamp(0.6 * x1 + 0.4 * x2, 0.0, 1.0) for x1 in xs]

        # Smooth prediction curves across frames
        if smooth_preds is not None:
            for j in range(len(xs)):
                smooth_preds[0][j] = smooth_preds[0][j] + (preds[j] - smooth_preds[0][j]) * 0.1
            preds = smooth_preds[0]

        ax.plot(xs, targets, color='#ffb74d', linewidth=1.2, alpha=0.75, label='Target')
        if trained_preds is not None:
            ax.plot(xs, trained_preds, color='#9e9e9e', linewidth=1.0, linestyle='--', alpha=0.7, label='Trained')
        ax.plot(xs, preds, color='#64b5f6', linewidth=1.6, label='Current')
        ax.set_ylim(-0.1, 1.1)
        ax.legend(loc='upper right', fontsize=7)

    fig.tight_layout(pad=1)
    canvas = FigureCanvasAgg(fig)
    canvas.draw()
    buf = canvas.buffer_rgba()
    surf = pygame.image.frombuffer(buf, (w, h), 'RGBA')
    return surf.copy()

# ---------------------------
# Prediction heatmap (smaller)
# ---------------------------

def draw_prediction_map(screen, net, rect, sample=90):
    x0, y0, w, h = rect
    surf = pygame.Surface((sample, sample))
    vmin, vmax = 1e9, -1e9
    vals = [[0.0 for _ in range(sample)] for _ in range(sample)]

    for i in range(sample):
        for j in range(sample):
            x = i / (sample - 1)
            y = j / (sample - 1)
            p = net.predict([x, y])
            vals[j][i] = p
            vmin = min(vmin, p)
            vmax = max(vmax, p)

    rng = max(1e-7, vmax - vmin)
    for i in range(sample):
        for j in range(sample):
            t = (vals[j][i] - vmin) / rng
            color = mix_color(COLD, HOT, t)
            surf.set_at((i, j), color)

    surf = pygame.transform.smoothscale(surf, (w, h))
    screen.blit(surf, (x0, y0))
    pygame.draw.rect(screen, (80, 80, 80), rect, 2)


# ---------------------------
# Controls layout
# ---------------------------
def layout_controls(ctrl_rect, buttons, lr_slider, speed_slider):
    pad = 12
    btn_h = 32
    gap = 8
    col_w = (ctrl_rect.w - pad * 3) // 2
    x1 = ctrl_rect.x + pad
    x2 = x1 + col_w + pad
    y_start = ctrl_rect.y + 60

    for i, b in enumerate(buttons):
        col = i % 2
        row = i // 2
        x = x1 if col == 0 else x2
        y = y_start + row * (btn_h + gap)
        b.rect = pygame.Rect(x, y, col_w, btn_h)

    rows = (len(buttons) + 1) // 2
    slider_y = y_start + rows * (btn_h + gap) + 16
    slider_w = ctrl_rect.w - 2 * pad
    lr_slider.rect = pygame.Rect(ctrl_rect.x + pad, slider_y, slider_w, 18)
    speed_slider.rect = pygame.Rect(ctrl_rect.x + pad, slider_y + 70, slider_w, 18)


# ---------------------------
# Main
# ---------------------------

def main():
    pygame.init()
    screen = pygame.display.set_mode((WIDTH, HEIGHT))
    pygame.display.set_caption('Neural Network Visual Lab')
    clock = pygame.time.Clock()
    font = pygame.font.SysFont('consolas', 18)
    small = pygame.font.SysFont('consolas', 14)

    seed = 0
    dataset_name = 'sin'
    hidden = 3
    depth = 1
    activation = 'tanh'

    X, y = make_dataset(dataset_name, n=400, seed=seed)
    net = MLP(hidden=hidden, depth=depth, seed=seed, activation=activation)
    viz = Visualizer()
    # temp layout; will rebuild after layout is computed
    viz.build_nodes(hidden, depth, pygame.Rect(320, 20, 630, 520))
    layout_set = False

    paused = False
    step_once = False
    show_weights = True
    mode = 'train'
    trained_snapshot = net.clone_weights()
    chart_mode = 'loss'
    chart_surface = None
    chart_last_update = 0
    chart_smooth_preds = [[0.0 for _ in range(160)]]
    minimal_mode = False

    lr_slider = Slider(970, 140, 270, 'Learning Rate', 0.001, 0.2, 0.06)
    speed_slider = Slider(970, 230, 270, 'Steps / Frame', 1, 12, 3)

    def rebuild():
        nonlocal net, X, y, trained_snapshot, layout_set, total_steps, chart_smooth_preds
        X, y = make_dataset(dataset_name, n=400, seed=seed)
        net = MLP(hidden=hidden, depth=depth, seed=seed, activation=activation)
        viz.build_nodes(hidden, depth, NET_RECT)
        trained_snapshot = net.clone_weights()
        layout_set = True
        total_steps = 0
        chart_smooth_preds = [[0.0 for _ in range(160)]]

    def toggle_pause():
        nonlocal paused
        paused = not paused

    def step():
        nonlocal step_once
        step_once = True

    def reseed():
        nonlocal seed
        seed += 1
        rebuild()

    def toggle_dataset():
        nonlocal dataset_name
        dataset_name = 'cos' if dataset_name == 'sin' else ('linear' if dataset_name == 'cos' else 'sin')
        rebuild()

    def toggle_activation():
        nonlocal activation
        activation = 'tanh' if activation == 'sigmoid' else ('relu' if activation == 'tanh' else 'sigmoid')
        net.set_activation(activation)

    def add_hidden():
        nonlocal hidden
        hidden = min(8, hidden + 1)
        rebuild()

    def sub_hidden():
        nonlocal hidden
        hidden = max(1, hidden - 1)
        rebuild()

    def toggle_weights():
        nonlocal show_weights
        show_weights = not show_weights

    def toggle_mode():
        nonlocal mode, trained_snapshot
        if mode == 'train':
            mode = 'test'
            trained_snapshot = net.clone_weights()
        else:
            mode = 'train'

    def reset_weights():
        nonlocal trained_snapshot
        net.restore_weights(trained_snapshot)

    def set_chart(mode_name):
        nonlocal chart_mode
        chart_mode = mode_name

    def toggle_depth():
        nonlocal depth
        depth = 2 if depth == 1 else 1
        rebuild()

    def toggle_minimal():
        nonlocal minimal_mode, layout_set
        minimal_mode = not minimal_mode
        layout_set = False

    buttons = []
    buttons.append(Button((970, 20, 120, 32), 'Pause', toggle_pause))
    buttons.append(Button((1115, 20, 120, 32), 'Step', step))
    buttons.append(Button((970, 60, 120, 32), 'Reseed', reseed))
    buttons.append(Button((1115, 60, 120, 32), 'Dataset', toggle_dataset))

    buttons.append(Button((970, 320, 120, 32), 'Activation', toggle_activation))
    buttons.append(Button((1115, 320, 120, 32), '+Hidden', add_hidden))
    buttons.append(Button((1115, 360, 120, 32), '-Hidden', sub_hidden))
    buttons.append(Button((970, 360, 120, 32), 'Weights', toggle_weights))

    buttons.append(Button((970, 410, 120, 32), 'Mode', toggle_mode))
    buttons.append(Button((1115, 410, 120, 32), 'Reset', reset_weights))
    buttons.append(Button((970, 450, 120, 32), 'Depth', toggle_depth))
    buttons.append(Button((970, 500, 120, 32), 'Chart Loss', lambda: set_chart('loss')))
    buttons.append(Button((1115, 500, 120, 32), 'Chart Pred', lambda: set_chart('pred')))
    buttons.append(Button((970, 540, 120, 32), 'Minimal', toggle_minimal))

    dragging_node = None
    dragging_bias = None
    edit_active = False
    edit_text = ''
    edit_target = None

    iter_idx = 0
    total_steps = 0
    max_steps = 10000
    losses = []
    loss_window = []
    loss_window_size = 200
    acc_history = []

    def apply_edit():
        nonlocal edit_active, edit_text, edit_target
        if not edit_target:
            return
        try:
            value = float(edit_text)
        except ValueError:
            edit_active = False
            edit_text = ''
            edit_target = None
            return
        layer = edit_target[0]
        if layer == 'w1':
            _, i, j = edit_target
            net.w1[i][j] = value
        elif layer == 'w2':
            _, i, j = edit_target
            net.w2[i][j] = value
        elif layer == 'w3':
            _, i, j = edit_target
            net.w3[i][j] = value
        elif layer == 'b1':
            _, i = edit_target
            net.b1[i] = value
        elif layer == 'b2':
            _, i = edit_target
            net.b2[i] = value
        elif layer == 'b3':
            _, i = edit_target
            net.b3[i] = value
        edit_active = False
        edit_text = ''
        edit_target = None

    def compute_accuracy():
        preds = [net.predict(x) for x in X]
        y_true = [t[0] for t in y]
        mse = sum((p - t) ** 2 for p, t in zip(preds, y_true)) / max(1, len(y_true))
        mean = sum(y_true) / max(1, len(y_true))
        var = sum((t - mean) ** 2 for t in y_true) / max(1, len(y_true))
        if var < 1e-7:
            return 0.0
        r2 = 1.0 - mse / var
        return clamp(r2, -1.0, 1.0)

    running = True
    while running:
        clock.tick(FPS)
        ttime = pygame.time.get_ticks() / 1000.0

        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False

            for b in buttons:
                b.handle_event(event)
            lr_slider.handle_event(event)
            speed_slider.handle_event(event)

            if event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
                mx, my = event.pos

                for layer, i, bx, by in viz.bias_handles(net, depth, hidden):
                    if abs(mx - bx) <= 10 and abs(my - by) <= 10:
                        dragging_bias = (layer, i, mx, my)
                        break

                if dragging_bias is None:
                    for node in viz.nodes:
                        if math.hypot(mx - node.x, my - node.y) <= 20:
                            dragging_node = node
                            break

                if mode == 'test' and dragging_node is None and dragging_bias is None:
                    best = None
                    best_d = 1e9
                    for layer, i, j, a, b in viz.edges(depth, hidden):
                        d = point_line_distance(mx, my, a.x, a.y, b.x, b.y)
                        if d < best_d:
                            best_d = d
                            best = (layer, i, j)
                    if best and best_d < 12:
                        layer, i, j = best
                        if layer == 'w1':
                            edit_text = f'{net.w1[i][j]:.3f}'
                        elif layer == 'w2':
                            edit_text = f'{net.w2[i][j]:.3f}'
                        else:
                            edit_text = f'{net.w3[i][j]:.3f}'
                        edit_target = best
                        edit_active = True

                if mode == 'test' and dragging_bias is not None:
                    layer, i, _, _ = dragging_bias
                    if layer == 'b1':
                        val = net.b1[i]
                    elif layer == 'b2':
                        val = net.b2[i]
                    else:
                        val = net.b3[i]
                    edit_text = f'{val:.3f}'
                    edit_target = (layer, i)
                    edit_active = True

            if event.type == pygame.MOUSEBUTTONUP and event.button == 1:
                dragging_node = None
                dragging_bias = None

            if event.type == pygame.MOUSEMOTION and dragging_node:
                mx, my = event.pos
                # Clamp node within network card bounds
                radius = 20
                mx = clamp(mx, NET_RECT.x + radius, NET_RECT.x + NET_RECT.w - radius)
                my = clamp(my, NET_RECT.y + radius, NET_RECT.y + NET_RECT.h - radius)
                dragging_node.tx, dragging_node.ty = mx, my

            if event.type == pygame.MOUSEMOTION and dragging_bias and mode == 'test':
                layer, i, ox, oy = dragging_bias
                dy = event.pos[1] - oy
                delta = -dy * 0.01
                if layer == 'b1':
                    net.b1[i] += delta
                elif layer == 'b2':
                    net.b2[i] += delta
                else:
                    net.b3[i] += delta
                dragging_bias = (layer, i, event.pos[0], event.pos[1])

            if edit_active and event.type == pygame.KEYDOWN:
                if event.key == pygame.K_RETURN:
                    apply_edit()
                elif event.key == pygame.K_ESCAPE:
                    edit_active = False
                    edit_text = ''
                    edit_target = None
                elif event.key == pygame.K_BACKSPACE:
                    edit_text = edit_text[:-1]
                else:
                    if event.unicode in '0123456789.-':
                        edit_text += event.unicode
            if event.type == pygame.KEYDOWN:
                if event.key == pygame.K_m:
                    toggle_minimal()

        # Train
        steps = int(speed_slider.value)
        if mode == 'train' and not paused:
            for _ in range(steps):
                if total_steps >= max_steps:
                    paused = True
                    break
                sample_idx = total_steps % len(X)
                x = X[sample_idx]
                t = y[sample_idx][0]
                net.forward(x)
                loss = net.backward(x, t, lr=lr_slider.value)
                losses.append(loss)
                loss_window.append(loss)
                if len(loss_window) > loss_window_size:
                    loss_window.pop(0)
                iter_idx += 1
                total_steps += 1
                avg_loss = sum(loss_window) / max(1, len(loss_window))
                if avg_loss <= 1e-6:
                    paused = True
                    trained_snapshot = net.clone_weights()
                    break
        elif mode == 'train' and step_once:
            if total_steps < max_steps:
                sample_idx = total_steps % len(X)
                x = X[sample_idx]
                t = y[sample_idx][0]
                net.forward(x)
                loss = net.backward(x, t, lr=lr_slider.value)
                losses.append(loss)
                loss_window.append(loss)
                if len(loss_window) > loss_window_size:
                    loss_window.pop(0)
                iter_idx += 1
                step_once = False
                total_steps += 1
                avg_loss = sum(loss_window) / max(1, len(loss_window))
                if avg_loss <= 1e-6:
                    paused = True
                    trained_snapshot = net.clone_weights()

        if len(losses) % 10 == 0:
            acc_history.append(compute_accuracy())

        # Layout rects
        margin = 20
        gutter = 20
        content_h = HEIGHT - 2 * margin

        if minimal_mode:
            NET_RECT = pygame.Rect(margin, 56, WIDTH - 2 * margin, HEIGHT - 76)
            MAP_RECT = pygame.Rect(0, 0, 0, 0)
            TRAIN_RECT = pygame.Rect(0, 0, 0, 0)
            CTRL_RECT = pygame.Rect(0, 0, 0, 0)
            MAP_INNER = pygame.Rect(0, 0, 0, 0)
            TRAIN_INNER = pygame.Rect(0, 0, 0, 0)
        else:
            left_w = 280
            right_w = 290
            center_w = WIDTH - (left_w + right_w + 2 * margin + 2 * gutter)

            left_x = margin
            center_x = left_x + left_w + gutter
            right_x = center_x + center_w + gutter
            top_y = margin

            left_top_h = (content_h - gutter) // 2
            left_bot_h = content_h - gutter - left_top_h

            MAP_RECT = pygame.Rect(left_x, top_y, left_w, left_top_h)
            TRAIN_RECT = pygame.Rect(left_x, top_y + left_top_h + gutter, left_w, left_bot_h)
            NET_RECT = pygame.Rect(center_x, top_y, center_w, content_h)
            CTRL_RECT = pygame.Rect(right_x, top_y, right_w, content_h)

            MAP_INNER = pygame.Rect(MAP_RECT.x + 10, MAP_RECT.y + 40, MAP_RECT.w - 20, MAP_RECT.h - 60)
            TRAIN_INNER = pygame.Rect(TRAIN_RECT.x + 10, TRAIN_RECT.y + 40, TRAIN_RECT.w - 20, TRAIN_RECT.h - 60)

        # Draw background
        screen.fill(BG)
        draw_status_bar(screen, font, mode, dataset_name, activation, minimal_mode)

        # Ensure nodes are inside the updated network rect (once per layout)
        if not layout_set:
            viz.build_nodes(hidden, depth, NET_RECT)
            layout_set = True

        # Small prediction map
        if not minimal_mode:
            draw_card(screen, MAP_RECT, 'Prediction Map', font, small)
            draw_prediction_map(screen, net, MAP_INNER)

        # Network card (center)
        draw_card(screen, NET_RECT, 'Network', font, small)
        viz.draw(screen, net, small, depth, hidden, show_weights=show_weights, t=ttime * 2)

        # Training card (Matplotlib)
        if not minimal_mode:
            chart_title = 'Training Chart'
            if mode == 'test' and chart_mode == 'pred':
                chart_title = 'Predicted vs Trained (Test Mode)'
            draw_card(screen, TRAIN_RECT, chart_title, font, small)
            chart_rect = TRAIN_INNER
            pygame.draw.rect(screen, (32, 36, 44), chart_rect)

            if pygame.time.get_ticks() - chart_last_update > 200:
                chart_surface = render_chart_surface(
                    chart_mode,
                    losses,
                    acc_history,
                    net,
                    dataset_name,
                    (chart_rect.w, chart_rect.h),
                    trained_snapshot=trained_snapshot,
                    net_meta={'hidden': hidden, 'depth': depth, 'activation': activation},
                    show_trained=(mode == 'test' and chart_mode == 'pred'),
                    smooth_preds=chart_smooth_preds
                )
                chart_last_update = pygame.time.get_ticks()

            if chart_surface:
                screen.blit(chart_surface, (chart_rect.x, chart_rect.y))

        # Controls card (right)
        if not minimal_mode:
            draw_card(screen, CTRL_RECT, 'Controls', font, small)
            layout_controls(CTRL_RECT, buttons, lr_slider, speed_slider)
            for b in buttons:
                active = (b.text == 'Pause' and paused) or (b.text == 'Mode' and mode == 'test') or (b.text == 'Minimal' and minimal_mode)
                b.draw(screen, font, active=active)

            lr_slider.draw(screen, small)
            speed_slider.draw(screen, small)

            last_in = getattr(net, 'last_input', [0.0, 0.0])
            avg_loss = sum(loss_window) / max(1, len(loss_window)) if loss_window else 0.0
            hud_lines = [
                f'Mode: {mode}',
                f'Dataset: {dataset_name}',
                f'Activation: {activation}',
                f'Hidden nodes: {hidden}',
                f'Depth: {depth}',
                f'Seed: {seed}',
                f'Step: {iter_idx}',
                f'Sample idx: {total_steps % len(X)}',
                f'Last loss: {losses[-1]:.4f}' if losses else 'Last loss: -',
                f'Avg loss (last {loss_window_size}): {avg_loss:.6f}',
                f'Last input: [{last_in[0]:.2f}, {last_in[1]:.2f}]',
                'Edit weights: click line (test mode)',
                'Edit biases: drag square (test mode)',
            ]
            hud_x = CTRL_RECT.x + 12
            hud_y = CTRL_RECT.y + CTRL_RECT.h - 220
            for i, line in enumerate(hud_lines):
                screen.blit(small.render(line, True, GRAY), (hud_x, hud_y + i * 20))

        if edit_active:
            pygame.draw.rect(screen, (32, 36, 44), (520, 580, 360, 40), border_radius=6)
            pygame.draw.rect(screen, (90, 90, 90), (520, 580, 360, 40), 2, border_radius=6)
            screen.blit(font.render('Edit value:', True, WHITE), (530, 585))
            screen.blit(font.render(edit_text, True, WHITE), (650, 585))

        pygame.display.flip()

    pygame.quit()
    sys.exit()


if __name__ == '__main__':
    main()

