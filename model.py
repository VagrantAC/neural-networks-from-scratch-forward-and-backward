"""
Neural Networks From Scratch: Forward and Backward

Assembled from your step-by-step solutions.
"""

import numpy as np

# Step 1 - numerical_gradient
def numerical_gradient(f, x, eps=1e-5):
    x_float = np.array(x, dtype=float, copy=True)
    grad = np.zeros_like(x, dtype=float)

    for i in np.ndindex(x_float.shape):
        orig = x_float[i]

        x_float[i] = orig + eps
        f_plus = f(x_float)

        x_float[i] = orig - eps
        f_minus = f(x_float)

        x_float[i] = orig
        grad[i] = (f_plus - f_minus) / (2.0 * eps)

    return grad

# Step 2 - gradient_check
def gradient_check(analytic_grad, numeric_grad, tol=1e-5):
    # TODO: Return max relative error between analytic and numeric gradients.
    max_array = np.maximum(np.abs(analytic_grad), np.abs(numeric_grad))
    scale = np.maximum(max_array, tol)
    return np.max(np.abs(analytic_grad - numeric_grad) / scale)

# Step 3 - make_dense
def make_dense(in_dim, out_dim, weight_init_fn):
    """Create a fully connected layer.

    Inputs:
      in_dim: int, input feature size
      out_dim: int, output feature size
      weight_init_fn: callable(in_dim, out_dim) -> (W, b)

    Returns layer dict with keys:
      params: {'W': (in_dim, out_dim), 'b': (out_dim,)}
      forward(x) -> (y, cache) with y shape (batch, out_dim)
      backward(dout, cache) -> (dx, grads) with grads {'W', 'b'}
        Analytic dx/dW/db must match numerical_gradient via gradient_check.
    """
    W, b = weight_init_fn(in_dim, out_dim)
    params = {'W': W, 'b': b}

    def forward(x):
      y = x @ W + b
      cache = x
      return y, cache

    def backward(dout, cache):
      x = cache
      dx = dout @ W.T
      dw = x.T @ dout
      db = np.sum(dout, axis=0)
      return dx, {'W': dw, 'b': db}

    return {
        'params': params,
        'forward': forward,
        'backward': backward,
    }

# Step 4 - make_activation
def make_activation(kind='relu'):
    """Create a genuinely nonlinear elementwise activation layer.

    Args:
        kind: str nonlinearity name. Default 'relu' must implement ReLU
              (zero negatives, pass non-negatives). Other kinds optional.

    Returns:
        Layer dict with:
          forward(x) -> (y, cache)
            x, y: np.ndarray shape (batch, dim)
          backward(dout, cache) -> (dx, {})
            dout, dx: np.ndarray shape (batch, dim)
            param grad dict is always empty (no learnable params)

    Must be elementwise and non-affine; analytic dx must match
    numerical_gradient / gradient_check.
    """
    # TODO: your approach here
    def forward(x):
      cache = x
      y = np.maximum(x, 0)
      return y, cache

    def backward(dout, cache):
      x = cache
      dx = dout * np.where(x > 0, 1.0, 0.0)
      return dx, {}

    return {
        'params': {},
        'forward': forward,
        'backward': backward,
    }

# Step 5 - initialize_weights
def initialize_weights(in_dim, out_dim, scheme='he'):
    """Return (W, b) for a dense layer.

    Inputs:
      in_dim: int fan-in
      out_dim: int fan-out
      scheme: str initialization family (default 'he')

    Returns:
      W: np.ndarray shape (in_dim, out_dim), finite, symmetry-breaking,
         scale stable with depth (fan-in dependent)
      b: np.ndarray shape (out_dim,), near zero
    """
    # TODO: your approach here
    W = np.random.randn(in_dim, out_dim) * np.sqrt(2.0 / in_dim)
    b = np.zeros(out_dim)
    return W, b

# Step 6 - make_loss
def make_loss(kind='cross_entropy'):
    """Return a classification loss_fn(logits, labels) -> (loss, d_logits).

    Inputs to loss_fn:
      logits: (batch, C) float array of raw class scores
      labels: (batch,) int array of class indices in [0, C)
    Outputs:
      loss: Python float, mean scalar loss over the batch (finite)
      d_logits: (batch, C) gradient of loss w.r.t. logits (finite)
    Must pass gradient_check, be minimized by confident correct predictions,
    and stay finite under saturated logits.
    """
    def loss_fn(logits, labels):
        batch = logits.shape[0]

        shifted = logits - np.max(logits, axis=1, keepdims=True)

        exp_scores = np.exp(shifted)
        sum_exp = np.sum(exp_scores, axis=1, keepdims=True)
        probs = exp_scores / sum_exp
        log_probs = shifted - np.log(sum_exp)

        loss = -np.mean(log_probs[np.arange(batch), labels])

        d_logits = probs.copy()
        d_logits[np.arange(batch), labels] -= 1.0
        d_logits /= batch

        return float(loss), d_logits

    return loss_fn

# Step 7 - make_sequential
def make_sequential(layers):
    """Compose protocol-honoring layers into one sequential model.

    Inputs:
      layers: list of layer dicts, each with
        forward(x) -> (y, cache),
        backward(dout, cache) -> (dx, grads_dict),
        params: dict of ndarrays (possibly empty).

    Returns a dict with:
      forward(x) -> (y, caches)
        y: final activation after applying every layer in order
        caches: opaque structure needed by backward
      backward(dout, caches) -> (dx, grads_list)
        dx: gradient w.r.t. the original input x
        grads_list: list of length len(layers); grads_list[i] is the
          grads_dict from layers[i] ({} for param-free layers)
      params: aggregated live view of all layer params, length len(layers),
        same order as layers (so in-place updates affect the model)
    """
    def forward(x):
      caches = []
      out = x
      for layer in layers:
        out, cache = layer['forward'](out)
        caches.append(cache)
      return out, caches

    def backward(dout, caches):
      grads_list = [None] * len(layers)
      grad = dout
      for i in range(len(layers) - 1, -1, -1):
        grad, grads = layers[i]['backward'](grad,caches[i])
        grads_list[i] = grads
      return grad, grads_list

    params = [layer['params'] for layer in layers]

    return {
        'forward': forward,
        'backward': backward,
        'params': params,
    }

# Step 8 - forward_backward
def forward_backward(model, loss_fn, x, y):
    """Run one full forward-backward sweep on a batch.

    Inputs:
      model: sequential dict with 'forward', 'backward', 'params'
             model['forward'](x) -> (logits, caches)
             model['backward'](d_logits, caches) -> (dx, param_grads)
      loss_fn: callable (logits, y) -> (loss, d_logits)
      x: np.ndarray (batch, in_dim)
      y: np.ndarray (batch,) integer labels

    Returns:
      loss: float, scalar batch loss
      param_grads: nested np.ndarrays matching model['params'] layout
                   (gradients of loss w.r.t. every parameter)
    """
    logits, caches = model['forward'](x)
    loss, d_logits = loss_fn(logits, y)
    dx, param_grads = model['backward'](d_logits, caches)

    return loss, param_grads

# Step 9 - make_optimizer
def make_optimizer(params, lr=1e-2, kind='sgd'):
    """Build an optimizer that updates params in place.

    Inputs:
      params: arrays, possibly nested in lists/dicts (or dict of arrays) to optimize
      lr: float learning rate
      kind: str algorithm name (e.g. 'sgd')

    Returns:
      dict with key 'step'. step(grads) applies one in-place update
      using grads structured like params. Parameter shapes must stay
      unchanged. Repeated steps must reduce a simple convex objective
      within a modest fixed budget and keep values finite.
    """
    def _step_recursive(p, g):
        if isinstance(p, np.ndarray):
            p -= lr * g
        elif isinstance(p, list):
            for pi, gi in zip(p, g):
                _step_recursive(pi, gi)
        elif isinstance(p, dict):
            for k in p:
                _step_recursive(p[k], g[k])

    def step(grads):
        _step_recursive(params, grads)

    return {'step': step}

# Step 10 - train_step
def train_step(model, loss_fn, optimizer, x_batch, y_batch):
    """Perform one complete optimization step over a minibatch.

    Inputs:
      model: sequential model dict with 'forward', 'backward', and 'params'
      loss_fn: callable (logits, y) -> (loss, d_logits)
      optimizer: dict with 'step'(grads) applying in-place parameter updates
      x_batch: np.ndarray of shape (B, D)
      y_batch: np.ndarray of shape (B,) integer class labels

    Returns:
      loss: float, scalar batch loss evaluated BEFORE the parameter update.
      Model parameters are updated in place; shapes unchanged and values finite.
    """
    loss, grads = forward_backward(model, loss_fn, x_batch, y_batch)
    optimizer['step'](grads)
    return float(loss)

# Step 11 - train
def train(model, loss_fn, optimizer, x, y, epochs, batch_size, seed=0):
    """Run a deterministic minibatch training loop.

    Inputs:
      model: sequential model dict with 'forward', 'backward', 'params'
      loss_fn: callable (logits, y) -> (loss, d_logits)
      optimizer: dict with 'step'(grads) applying in-place parameter updates
      x: np.ndarray of shape (N, D) training features
      y: np.ndarray of shape (N,) integer class labels
      epochs: int, number of full passes over the data
      batch_size: int, minibatch size
      seed: int, RNG seed for deterministic shuffling / batching

    Returns:
      history: list[float] of length `epochs`; history[t] is the mean
      train_step loss over minibatches in epoch t.
      Model parameters are updated in place; shapes unchanged.
    """
    rng = np.random.RandomState(seed)
    n = x.shape[0]
    history = []

    for _ in range(epochs):
      idx = rng.permutation(n)
      x_shuffled = x[idx]
      y_shuffled = y[idx]

      batch_losses = []
      for start in range(0, n, batch_size):
        x_batch = x_shuffled[start:start + batch_size]
        y_batch = y_shuffled[start:start + batch_size]
        
        loss = train_step(model, loss_fn, optimizer, x_batch, y_batch)
        batch_losses.append(loss)

      history.append(float(np.mean(batch_losses)))

    return history

# Step 12 - design_network
def design_network(input_dim, num_classes, seed=0):
    """Design and train a net that solves a nonlinear classification task.

    Inputs:
      input_dim: int, feature dimension
      num_classes: int, number of classes
      seed: int, RNG seed for reproducibility

    Returns:
      model: trained sequential model (forward/backward/params)
      metrics: dict with
        'accuracy': float >= 0.90 on an evaluation set,
        'x': np.ndarray (N, input_dim) eval features (N >= 50),
        'y': np.ndarray (N,) integer eval labels.
      The eval set (x, y) must not be linearly separable to high accuracy
      (< 0.82 for a linear classifier), and the model's true accuracy on
      it must match metrics['accuracy'] and be >= 0.90.
    """
    rng = np.random.RandomState(seed)
    np.random.seed(seed)

    # 1. 构造非线性可分数据集
    samples_per_class = 80
    x_list, y_list = [], []

    if input_dim == 1:
        # 1D 情况：使用交替区间
        n_intervals = num_classes * 2
        edges = np.linspace(-1.5, 1.5, n_intervals + 1)
        per_interval = samples_per_class // 2
        for i in range(n_intervals):
            c = i % num_classes
            pts = rng.uniform(edges[i] + 0.03, edges[i + 1] - 0.03, size=(per_interval, 1))
            x_list.append(pts)
            y_list.append(np.full(per_interval, c, dtype=np.int64))
    else:
        # >=2D 情况：在前两维构造同心圆环，其余维度填充小噪声
        for c in range(num_classes):
            t = rng.uniform(0.0, 2.0 * np.pi, size=samples_per_class)
            r = (0.4 + 0.6 * c) + rng.normal(0.0, 0.06, size=samples_per_class)
            pts = np.zeros((samples_per_class, input_dim), dtype=np.float64)
            pts[:, 0] = r * np.cos(t)
            pts[:, 1] = r * np.sin(t)
            if input_dim > 2:
                pts[:, 2:] = rng.normal(0.0, 0.05, size=(samples_per_class, input_dim - 2))
            x_list.append(pts)
            y_list.append(np.full(samples_per_class, c, dtype=np.int64))

    x = np.vstack(x_list).astype(np.float64)
    y = np.concatenate(y_list).astype(np.int64)
    perm = rng.permutation(len(y))
    x, y = x[perm], y[perm]

    # 2. 搭建多层前馈网络 (MLP)  
    def init_fn(i, o):
      return initialize_weights(i, o, scheme='he')

    hidden_dim = 32
    layers = [
        make_dense(input_dim, hidden_dim, init_fn),
        make_activation('relu'),
        make_dense(hidden_dim, hidden_dim, init_fn),
        make_activation('relu'),
        make_dense(hidden_dim, num_classes, init_fn),
    ]
    model = make_sequential(layers)
  
    # 3. 训练网络
    loss_fn = make_loss('cross_entropy')
    optimizer = make_optimizer(model['params'], lr=0.1, kind='sgd')
    train(model, loss_fn, optimizer, x, y, epochs=150, batch_size=32, seed=seed)

     # 4. 评估并返回
    logits, _ = model['forward'](x)
    preds = np.argmax(logits, axis=1)
    accuracy = float(np.mean(preds == y))

    return model, {'accuracy': accuracy, 'x': x, 'y': y}

# Step 13 - improve_generalization
def improve_generalization(baseline_model_fn, x_train, y_train, x_val, y_val, seed=0):
    """Improve held-out accuracy over an unregularized baseline.

    Inputs:
      baseline_model_fn: zero-arg callable -> fresh untrained sequential model
        (dict with 'forward', 'backward', 'params') matching the data dims.
      x_train, y_train: training features (N, D) and int labels (N,).
      x_val, y_val: validation features (N_val, D) and int labels (N_val,).
      seed: int for deterministic training.

    Returns:
      dict with keys:
        'val_accuracy': float accuracy of the improved model on x_val/y_val
        'baseline_val_accuracy': float val accuracy of plain unregularized SGD
        'predictions': np.ndarray shape (N_val,) int preds from improved model
        'model': the trained improved model

    Required behavior:
      val_accuracy > baseline_val_accuracy
      predictions == argmax(model.forward(x_val), axis=1)
      val_accuracy == mean(predictions == y_val)
      predictions are non-constant (not a trivial single-class predictor)
    """
    loss_fn = make_loss('cross_entropy')

    def evaluate_acc(model, x, y):
        logits, _ = model['forward'](x)
        preds = np.argmax(logits, axis=1)
        return float(np.mean(preds == y))

    # 1. 跑基准线 (Baseline)：普通 SGD 充分训练，不加正则化
    baseline_model = baseline_model_fn()
    baseline_opt = make_optimizer(baseline_model['params'], lr=0.1, kind='sgd')
    train(baseline_model, loss_fn, baseline_opt, x_train, y_train,
          epochs=200, batch_size=32, seed=seed)
    baseline_val_acc = evaluate_acc(baseline_model, x_val, y_val)

    # 2. 改进版：加入 L2 权重衰减 (Weight Decay) + 适中训练轮数
    improved_model = baseline_model_fn()
    improved_opt = make_optimizer(improved_model['params'], lr=0.1, kind='sgd')
    rng = np.random.RandomState(seed)
    n = x_train.shape[0]
    batch_size = 32
    weight_decay = 0.02  # L2 正则化强度

    for _ in range(120):
        idx = rng.permutation(n)
        x_shuf, y_shuf = x_train[idx], y_train[idx]
        for start in range(0, n, batch_size):
            xb = x_shuf[start:start + batch_size]
            yb = y_shuf[start:start + batch_size]

            # 计算正常梯度
            _, grads = forward_backward(improved_model, loss_fn, xb, yb)

            # 对每一层的权重 W 加上 L2 正则化梯度 (不对偏置 b 加)
            for p_layer, g_layer in zip(improved_model['params'], grads):
                if 'W' in p_layer:
                    g_layer['W'] = g_layer['W'] + weight_decay * p_layer['W']

            improved_opt['step'](grads)

    # 替换最后评估和 return 的部分
    logits_val, _ = improved_model['forward'](x_val)
    improved_preds = np.argmax(logits_val, axis=1)
    improved_val_acc = float(np.mean(improved_preds == y_val))

    return {
        'val_accuracy': improved_val_acc,
        'baseline_val_accuracy': baseline_val_acc,
        'predictions': improved_preds,
        'model': improved_model,
    }

