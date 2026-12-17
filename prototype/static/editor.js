const modes = new Set(["original", "overlay", "mask", "isolated"]);
const clamp = (value, low, high) => Math.max(low, Math.min(high, value));
const copyPoints = (points) => points.map(([x, y]) => [x, y]);
const distance = (a, b) => Math.hypot(a[0] - b[0], a[1] - b[1]);
const midpoint = (a, b) => [(a[0] + b[0]) / 2, (a[1] + b[1]) / 2];

// All saved coordinates address pixel centers in the oriented original raster.
// Width/height on the preview image can differ from the original dimensions.
export class PolygonEditor {
  constructor(canvas, onChange = () => {}) {
    this.canvas = canvas;
    this.ctx = canvas.getContext("2d");
    this.onChange = onChange;
    this.mode = "overlay";
    this.points = [];
    this.history = [];
    this.closed = false;
    this.image = null;
    this.width = 1;
    this.height = 1;
    this.view = { width: 0, height: 0, scale: 1, left: 0, top: 0 };
    this.zoomLevel = 1;
    this.panEnabled = false;
    this.pointers = new Map();
    this.gesture = null;
    this.listeners = new AbortController();
    const listen = (name, fn) =>
      canvas.addEventListener(name, fn, {
        signal: this.listeners.signal,
        passive: false,
      });
    listen("pointerdown", (e) => this.pointerDown(e));
    listen("pointermove", (e) => this.pointerMove(e));
    listen("pointerup", (e) => this.pointerEnd(e, false));
    listen("pointercancel", (e) => this.pointerEnd(e, true));
    listen("lostpointercapture", (e) => this.pointerEnd(e, true));
    listen("wheel", (e) => {
      if (!this.image) return;
      e.preventDefault();
      const units =
        e.deltaMode === 1 ? 16 : e.deltaMode === 2 ? this.view.height : 1;
      this.zoomAt(
        Math.exp(-clamp(e.deltaY * units, -250, 250) * 0.003),
        this.local(e),
      );
    });
    this.previousTouchAction = canvas.style.touchAction;
    canvas.style.touchAction = "none";
    this.updateCursor();
    this.resizeObserver = new ResizeObserver(() => this.resize());
    this.resizeObserver.observe(canvas);
    this.resize();
  }

  setImage(image, width, height, points = []) {
    if (
      !Number.isInteger(width) ||
      !Number.isInteger(height) ||
      width <= 0 ||
      height <= 0
    ) {
      throw new Error("Invalid original image dimensions.");
    }
    if (
      points.some(
        ([x, y]) =>
          !Number.isInteger(x) ||
          !Number.isInteger(y) ||
          x < 0 ||
          x >= width ||
          y < 0 ||
          y >= height,
      )
    ) {
      throw new Error(
        "Polygon points must be integer original-image coordinates.",
      );
    }
    this.image = image;
    this.width = width;
    this.height = height;
    this.points = copyPoints(points);
    this.closed = points.length >= 3;
    this.history = [];
    this.pointers.clear();
    this.gesture = null;
    this.mask = null;
    this.isolated = null;
    this.resize();
    this.fit();
  }

  setMode(mode) {
    if (!modes.has(mode)) throw new Error("Unknown ROI view.");
    this.mode = mode;
    this.updateCursor();
    this.draw();
  }

  // Optional: display the server's exact binary raster after mask validation.
  // The input is a conventional black/white image (the white pixels are tissue).
  setMaskImage(mask) {
    this.mask = mask;
    this.isolated = null;
    if (mask && this.image) {
      const bitmap = document.createElement("canvas");
      bitmap.width = mask.naturalWidth || mask.width;
      bitmap.height = mask.naturalHeight || mask.height;
      const ctx = bitmap.getContext("2d");
      ctx.drawImage(mask, 0, 0);
      const rgba = ctx.getImageData(0, 0, bitmap.width, bitmap.height);
      for (let i = 0; i < rgba.data.length; i += 4)
        rgba.data[i + 3] = rgba.data[i];
      ctx.putImageData(rgba, 0, 0);
      ctx.globalCompositeOperation = "source-in";
      ctx.drawImage(this.image, 0, 0, bitmap.width, bitmap.height);
      this.isolated = bitmap;
    }
    this.draw();
  }

  getPoints() {
    return copyPoints(this.points);
  }
  isClosed() {
    return this.closed;
  }

  save() {
    this.history.push({ points: this.getPoints(), closed: this.closed });
  }

  changed() {
    this.mask = null;
    this.isolated = null;
    this.draw();
    this.onChange(this.getPoints(), this.closed);
  }

  close() {
    if (this.closed) return true;
    if (this.points.length < 3) return false;
    this.save();
    this.closed = true;
    this.changed();
    return true;
  }

  undo() {
    const previous = this.history.pop();
    if (!previous) return;
    this.points = previous.points;
    this.closed = previous.closed;
    this.changed();
  }

  reset() {
    if (!this.points.length) return;
    this.save();
    this.points = [];
    this.closed = false;
    this.changed();
  }

  setPan(enabled) {
    this.panEnabled = Boolean(enabled);
    this.updateCursor();
  }

  updateCursor() {
    this.canvas.style.cursor =
      this.panEnabled || this.mode !== "overlay" ? "grab" : "crosshair";
  }

  local(e) {
    const rect = this.canvas.getBoundingClientRect();
    return [e.clientX - rect.left, e.clientY - rect.top];
  }

  fitScale() {
    return Math.min(
      this.view.width / this.width,
      this.view.height / this.height,
    );
  }

  fit() {
    const v = this.view;
    if (!v.width || !v.height) return;
    this.zoomLevel = 1;
    v.scale = this.fitScale();
    v.left = (v.width - this.width * v.scale) / 2;
    v.top = (v.height - this.height * v.scale) / 2;
    this.draw();
  }

  zoom(factor) {
    this.zoomAt(factor, [this.view.width / 2, this.view.height / 2]);
  }

  zoomAt(factor, from, to = from) {
    if (
      !Number.isFinite(factor) ||
      factor <= 0 ||
      !this.view.width ||
      !this.view.height
    )
      return;
    const v = this.view;
    const x = (from[0] - v.left) / v.scale;
    const y = (from[1] - v.top) / v.scale;
    this.zoomLevel = clamp(this.zoomLevel * factor, 1, 32);
    v.scale = this.fitScale() * this.zoomLevel;
    v.left = to[0] - x * v.scale;
    v.top = to[1] - y * v.scale;
    this.keepVisible();
    this.draw();
  }

  keepVisible() {
    const v = this.view;
    const w = this.width * v.scale,
      h = this.height * v.scale;
    v.left = w <= v.width ? (v.width - w) / 2 : clamp(v.left, v.width - w, 0);
    v.top = h <= v.height ? (v.height - h) / 2 : clamp(v.top, v.height - h, 0);
  }

  resize() {
    const rect = this.canvas.getBoundingClientRect();
    if (!rect.width || !rect.height) return;
    const v = this.view;
    const centerX = v.width ? (v.width / 2 - v.left) / v.scale : this.width / 2;
    const centerY = v.height
      ? (v.height / 2 - v.top) / v.scale
      : this.height / 2;
    const dpr = window.devicePixelRatio || 1;
    this.canvas.width = Math.round(rect.width * dpr);
    this.canvas.height = Math.round(rect.height * dpr);
    v.width = rect.width;
    v.height = rect.height;
    v.scale = this.fitScale() * this.zoomLevel;
    v.left = rect.width / 2 - centerX * v.scale;
    v.top = rect.height / 2 - centerY * v.scale;
    this.keepVisible();
    this.draw();
  }

  screen([x, y]) {
    const v = this.view;
    return [v.left + (x + 0.5) * v.scale, v.top + (y + 0.5) * v.scale];
  }

  pixel([x, y], allowClamping = false) {
    const v = this.view;
    const px = Math.floor((x - v.left) / v.scale),
      py = Math.floor((y - v.top) / v.scale);
    if (
      !allowClamping &&
      (px < 0 || px >= this.width || py < 0 || py >= this.height)
    )
      return null;
    return [clamp(px, 0, this.width - 1), clamp(py, 0, this.height - 1)];
  }

  vertexAt(point, radius) {
    let match = -1,
      nearest = radius;
    this.points.forEach((vertex, i) => {
      const d = distance(point, this.screen(vertex));
      if (d <= nearest) {
        nearest = d;
        match = i;
      }
    });
    return match;
  }

  edgeAt(point, radius) {
    let match = -1,
      nearest = radius;
    this.points.forEach((vertex, i) => {
      const a = this.screen(vertex),
        b = this.screen(this.points[(i + 1) % this.points.length]);
      const dx = b[0] - a[0],
        dy = b[1] - a[1];
      const lengthSquared = dx * dx + dy * dy;
      if (!lengthSquared) return;
      const t = clamp(
        ((point[0] - a[0]) * dx + (point[1] - a[1]) * dy) / lengthSquared,
        0,
        1,
      );
      const d = distance(point, [a[0] + t * dx, a[1] + t * dy]);
      if (d <= nearest) {
        nearest = d;
        match = i;
      }
    });
    return match;
  }

  pointerDown(e) {
    if (!this.image || e.button > 1 || this.pointers.size >= 2) return;
    e.preventDefault();
    const point = this.local(e);
    this.canvas.setPointerCapture(e.pointerId);
    this.pointers.set(e.pointerId, point);
    if (this.pointers.size === 2) {
      // The first finger may have started moving a vertex before the second landed.
      this.cancelVertexMove();
      this.gesture = { kind: "pinch" };
      return;
    }
    if (
      this.panEnabled ||
      this.mode !== "overlay" ||
      e.button === 1 ||
      e.shiftKey
    ) {
      this.gesture = { kind: "pan" };
      return;
    }
    const radius = e.pointerType === "touch" ? 17 : 10;
    const vertex = this.vertexAt(point, radius);
    this.gesture = {
      kind: vertex < 0 ? "tap" : "vertex",
      vertex,
      start: point,
      original: vertex < 0 ? null : [...this.points[vertex]],
      moved: false,
      radius,
    };
  }

  pointerMove(e) {
    if (!this.pointers.has(e.pointerId)) return;
    e.preventDefault();
    const previous = this.pointers.get(e.pointerId),
      point = this.local(e);
    const before = [...this.pointers.values()];
    this.pointers.set(e.pointerId, point);
    const g = this.gesture;
    if (!g) return;
    if (g.kind === "pinch" && this.pointers.size === 2) {
      const after = [...this.pointers.values()];
      const gap = distance(...before);
      if (gap > 1)
        this.zoomAt(
          distance(...after) / gap,
          midpoint(...before),
          midpoint(...after),
        );
    } else if (g.kind === "pan") {
      this.view.left += point[0] - previous[0];
      this.view.top += point[1] - previous[1];
      this.keepVisible();
      this.draw();
    } else if (
      g.kind === "vertex" &&
      (g.moved || distance(point, g.start) > 3)
    ) {
      g.moved = true;
      this.points[g.vertex] = this.pixel(point, true);
      this.draw();
    }
  }

  cancelVertexMove() {
    const g = this.gesture;
    if (g?.kind === "vertex" && g.moved) {
      this.points[g.vertex] = g.original;
      this.draw();
    }
  }

  pointerEnd(e, cancelled) {
    if (!this.pointers.has(e.pointerId)) return;
    this.pointers.delete(e.pointerId);
    const g = this.gesture;
    if (cancelled) this.cancelVertexMove();
    if (!cancelled && g?.kind === "vertex" && g.moved) {
      const next = this.pixel(this.local(e), true);
      this.points[g.vertex] = g.original;
      this.save();
      this.points[g.vertex] = next;
      this.changed();
    } else if (
      !cancelled &&
      g?.kind === "vertex" &&
      g.vertex === 0 &&
      !this.closed
    ) {
      this.close();
    } else if (
      !cancelled &&
      g?.kind === "tap" &&
      distance(this.local(e), g.start) < 8
    ) {
      const point = this.pixel(g.start);
      if (point) {
        const insertion = this.closed
          ? this.edgeAt(g.start, g.radius) + 1
          : this.points.length;
        if (!this.closed || insertion > 0) {
          this.save();
          this.points.splice(insertion, 0, point);
          this.changed();
        }
      }
    }
    // A finger lifted from a pinch cannot accidentally add a vertex.
    this.gesture = this.pointers.size ? { kind: "pan" } : null;
  }

  draw() {
    const ctx = this.ctx,
      v = this.view;
    if (!v.width || !v.height) return;
    ctx.setTransform(
      this.canvas.width / v.width,
      0,
      0,
      this.canvas.height / v.height,
      0,
      0,
    );
    ctx.fillStyle =
      this.mode === "mask" || this.mode === "isolated" ? "#000" : "#231e20";
    ctx.fillRect(0, 0, v.width, v.height);
    if (!this.image) return;
    const w = this.width * v.scale,
      h = this.height * v.scale;
    const image = (source) => ctx.drawImage(source, v.left, v.top, w, h);
    if (this.mode === "mask" && this.mask) {
      ctx.imageSmoothingEnabled = false;
      image(this.mask);
      ctx.imageSmoothingEnabled = true;
      return;
    }
    if (this.mode === "isolated" && this.isolated) {
      image(this.isolated);
      return;
    }
    if (this.mode === "original" || this.mode === "overlay") image(this.image);
    if (this.mode === "original" || !this.points.length) return;
    const screenPoints = this.points.map((point) => this.screen(point));
    ctx.beginPath();
    screenPoints.forEach(([x, y], i) => {
      if (i === 0) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
    });
    if (this.closed) ctx.closePath();
    if (this.mode === "mask") {
      if (this.closed) {
        ctx.fillStyle = "#fff";
        ctx.fill();
      }
      return;
    }
    if (this.mode === "isolated") {
      if (this.closed) {
        ctx.save();
        ctx.clip();
        image(this.image);
        ctx.restore();
      }
      return;
    }
    if (this.closed) {
      ctx.fillStyle = "rgba(41, 186, 171, .16)";
      ctx.fill();
    }
    ctx.lineJoin = "round";
    ctx.strokeStyle = "#142928";
    ctx.lineWidth = 4;
    ctx.stroke();
    ctx.strokeStyle = "#76efe1";
    ctx.lineWidth = 2;
    ctx.stroke();
    screenPoints.forEach(([x, y], i) => {
      ctx.beginPath();
      ctx.arc(x, y, i === 0 && !this.closed ? 5.5 : 3.6, 0, 2 * Math.PI);
      ctx.fillStyle = i === 0 && !this.closed ? "#ffe29c" : "#e9fffc";
      ctx.fill();
      ctx.lineWidth = 1.5;
      ctx.strokeStyle = "#153c36";
      ctx.stroke();
    });
  }

  destroy() {
    this.listeners.abort();
    this.resizeObserver.disconnect();
    this.pointers.clear();
    this.gesture = null;
    this.image = this.mask = this.isolated = null;
    this.canvas.style.touchAction = this.previousTouchAction;
    this.canvas.style.cursor = "";
  }
}
