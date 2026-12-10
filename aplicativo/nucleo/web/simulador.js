// Reproducción de la decisión del modelo, minuto a minuto.
// Corre en el navegador: recibe los datos del participante una sola vez y anima
// la curva, la línea del instante actual y los contadores sin volver a Python.
// Todos los textos y los datos vienen de Python (nucleo/simulador.py).

const ESTADO = new WeakMap();
const NS = "http://www.w3.org/2000/svg";
const MARGEN = { izq: 70, der: 18, arr: 34, aba: 46 };
const ALTO = 320;
const TRAZOS = { solid: "", dash: "8 5", dot: "2 4" };

function fmt(v, dec) {
  return Number(v).toFixed(dec);
}

function porcentaje(parte, total) {
  return total > 0 ? fmt((100 * parte) / total, 0) + " %" : "—";
}

function plantilla(texto, valores) {
  return texto.replace(/\{(\w+)\}/g, (_, k) => (k in valores ? valores[k] : ""));
}

// Índice del último punto con x <= t (búsqueda binaria)
function indiceHasta(x, t) {
  let lo = 0, hi = x.length - 1, k = -1;
  while (lo <= hi) {
    const mid = (lo + hi) >> 1;
    if (x[mid] <= t) { k = mid; lo = mid + 1; } else { hi = mid - 1; }
  }
  return k;
}

// Tramos continuos de la curva (se corta entre condiciones)
function tramosContinuos(x, salto) {
  const cortes = [0];
  for (let i = 1; i < x.length; i++) if (x[i] - x[i - 1] > salto) cortes.push(i);
  cortes.push(x.length);
  const salida = [];
  for (let i = 0; i < cortes.length - 1; i++) salida.push([cortes[i], cortes[i + 1]]);
  return salida;
}

function dibujarGrafica(raiz, d, ancho) {
  const W = Math.max(480, ancho);
  const pw = W - MARGEN.izq - MARGEN.der;
  const ph = ALTO - MARGEN.arr - MARGEN.aba;
  const sx = (v) => MARGEN.izq + (v / d.total) * pw;
  const sy = (p) => MARGEN.arr + (1 - p) * ph;
  const e = d.textos;
  let s = `<svg xmlns="${NS}" width="${W}" height="${ALTO}" viewBox="0 0 ${W} ${ALTO}" role="img" aria-label="${e.alt}">`;
  s += `<defs><clipPath id="recorte"><rect id="recorte-rect" x="${MARGEN.izq}" y="0" width="0" height="${ALTO}"/></clipPath></defs>`;

  // Franjas de condición y fronteras con su nombre
  d.bloques.forEach((b, i) => {
    const c = d.condiciones[b.etiqueta];
    s += `<rect x="${sx(b.x0)}" y="${MARGEN.arr}" width="${sx(b.x1) - sx(b.x0)}" height="${ph}" fill="${c.color}" fill-opacity="${c.opacidad}"/>`;
    if (i > 0) s += `<line x1="${sx(b.x0)}" x2="${sx(b.x0)}" y1="${MARGEN.arr - 22}" y2="${MARGEN.arr + ph}" stroke="${d.colores.texto}" stroke-width="1"/>`;
    s += `<text x="${sx(b.x0) + 7}" y="${MARGEN.arr - 9}" class="cond${b.etiqueta === 2 ? " estres" : ""}">${c.nombre}</text>`;
  });

  // Rejilla, umbral y ejes
  [0, 0.25, 0.5, 0.75, 1].forEach((p) => {
    s += `<line x1="${MARGEN.izq}" x2="${MARGEN.izq + pw}" y1="${sy(p)}" y2="${sy(p)}" stroke="${d.colores.rejilla}" stroke-width="1"/>`;
    s += `<text x="${MARGEN.izq - 8}" y="${sy(p) + 4}" class="tick" text-anchor="end">${p}</text>`;
  });
  s += `<line x1="${MARGEN.izq}" x2="${MARGEN.izq + pw}" y1="${sy(d.umbral)}" y2="${sy(d.umbral)}" stroke="${d.colores.suave}" stroke-width="1.3" stroke-dasharray="2 4"/>`;
  s += `<text x="${MARGEN.izq + pw - 4}" y="${sy(d.umbral) - 6}" class="tick" text-anchor="end">${e.umbral}</text>`;
  for (let m = 0; m <= d.total + 1e-9; m += 5) {
    s += `<text x="${sx(m)}" y="${MARGEN.arr + ph + 18}" class="tick" text-anchor="middle">${m}</text>`;
  }
  s += `<text x="${MARGEN.izq + pw / 2}" y="${ALTO - 6}" class="eje" text-anchor="middle">${e.eje_x}</text>`;
  s += `<text transform="translate(16 ${MARGEN.arr + ph / 2}) rotate(-90)" class="eje" text-anchor="middle">${e.eje_y}</text>`;

  // Curvas (se descubren con el recorte a medida que avanza la reproducción)
  const partes = tramosContinuos(d.x, d.salto);
  s += `<g clip-path="url(#recorte)">`;
  d.orden.forEach((m) => {
    const md = d.modelos[m];
    const info = d.estilo_modelos[m];
    let banda = "", linea = "";
    partes.forEach(([a, b]) => {
      if (b - a < 2) return;
      let arriba = "", abajo = "";
      for (let i = a; i < b; i++) arriba += `${i === a ? "M" : "L"}${sx(d.x[i]).toFixed(1)},${sy(md.maxima[i]).toFixed(1)}`;
      for (let i = b - 1; i >= a; i--) abajo += `L${sx(d.x[i]).toFixed(1)},${sy(md.minima[i]).toFixed(1)}`;
      banda += arriba + abajo + "Z";
      for (let i = a; i < b; i++) linea += `${i === a ? "M" : "L"}${sx(d.x[i]).toFixed(1)},${sy(md.media[i]).toFixed(1)}`;
    });
    s += `<path d="${banda}" fill="${info.color}" fill-opacity="0.16" stroke="none"/>`;
    s += `<path d="${linea}" fill="none" stroke="${info.color}" stroke-width="2.2" stroke-dasharray="${TRAZOS[info.linea] || ""}" stroke-linejoin="round"/>`;
  });
  s += `</g>`;
  s += `<line id="cursor" x1="${MARGEN.izq}" x2="${MARGEN.izq}" y1="${MARGEN.arr}" y2="${MARGEN.arr + ph}" stroke="${d.colores.texto}" stroke-width="1.6" opacity="0"/>`;
  s += `</svg>`;
  raiz.querySelector(".grafica").innerHTML = s;
  return { sx };
}

function construirContadores(raiz, d) {
  const e = d.textos;
  const filas = d.orden.map((m) => {
    const info = d.estilo_modelos[m];
    const caja = (clave, titulo) =>
      `<div class="caja"><span class="titulo">${titulo}</span><b data-m="${m}" data-c="${clave}">—</b>` +
      `<small data-m="${m}" data-c="${clave}-det"></small></div>`;
    return `<div class="fila-contador"><p class="modelo" style="--color:${info.color}">${info.nombre}</p>` +
      caja("vp", e.detectado) + caja("fp", e.falsas) + caja("fn", e.no_detectado) + `</div>`;
  });
  raiz.querySelector(".contadores").innerHTML =
    `<p class="rotulo">${e.acumulado}</p>${filas.join("")}<p class="nota">${e.nota_contadores}</p>`;

  const tarjetas = d.orden.map((m) => {
    const info = d.estilo_modelos[m];
    const f = d.modelos[m].final;
    const vn = f.n_no_estres - f.fp;
    const celda = (valor, total, nombre, tipo) =>
      `<div class="celda ${tipo}"><b>${total > 0 ? fmt((100 * valor) / total, 1) : "—"} %</b><span>${nombre}</span>` +
      `<small>${plantilla(e.segmentos, { n: fmt(valor, 1) })}</small></div>`;
    return `<div class="matriz" style="--color:${info.color}"><p>${info.nombre}</p><div class="rejilla">` +
      celda(f.vp, f.n_estres, e.celdas[0], "ok") + celda(f.fn, f.n_estres, e.celdas[1], "falla") +
      celda(f.fp, f.n_no_estres, e.celdas[2], "falla") + celda(vn, f.n_no_estres, e.celdas[3], "ok") +
      `</div></div>`;
  });
  raiz.querySelector(".resultado").innerHTML =
    `<p class="rotulo">${e.resultado}</p><div class="matrices">${tarjetas.join("")}</div><p class="nota">${e.nota_resultado}</p>`;
}

function actualizar(raiz, d, est) {
  const t = est.t;
  const e = d.textos;
  const g = est.geom;
  const x = g ? g.sx(Math.min(t, d.total)) : 0;
  const rect = raiz.querySelector("#recorte-rect");
  const cursor = raiz.querySelector("#cursor");
  if (rect) rect.setAttribute("width", Math.max(0, x - MARGEN.izq + 1));
  if (cursor) {
    cursor.setAttribute("x1", x);
    cursor.setAttribute("x2", x);
    cursor.setAttribute("opacity", t > 0 ? 1 : 0);
  }

  // Condición en curso
  const bloque = d.bloques.find((b) => t >= b.x0 && t < b.x1) || d.bloques[d.bloques.length - 1];
  raiz.querySelector(".estado").innerHTML = plantilla(e.estado, {
    t: fmt(Math.min(t, d.total), 1), total: fmt(d.total, 1), condicion: d.condiciones[bloque.etiqueta].nombre,
  });

  // Contadores acumulados (solo cuando cambia el punto)
  const k = indiceHasta(d.x, t);
  if (k !== est.k) {
    est.k = k;
    d.orden.forEach((m) => {
      const md = d.modelos[m];
      const ne = k >= 0 ? d.n_estres[k] : 0;
      const nn = k >= 0 ? d.n_no_estres[k] : 0;
      const val = { vp: k >= 0 ? md.vp[k] : 0, fp: k >= 0 ? md.fp[k] : 0, fn: k >= 0 ? md.fn[k] : 0 };
      const total = { vp: ne, fp: nn, fn: ne };
      ["vp", "fp", "fn"].forEach((c) => {
        raiz.querySelector(`b[data-m="${m}"][data-c="${c}"]`).textContent = porcentaje(val[c], total[c]);
        raiz.querySelector(`small[data-m="${m}"][data-c="${c}-det"]`).textContent =
          total[c] > 0 ? plantilla(e.detalle, { a: fmt(val[c], 1), b: fmt(total[c], 0) }) : "";
      });
    });
  }

  const terminado = t >= d.total;
  raiz.querySelector(".contadores").hidden = terminado;
  raiz.querySelector(".resultado").hidden = !terminado;
  const boton = raiz.querySelector(".reproducir");
  boton.textContent = est.reproduciendo ? e.pausar : e.reproducir;
  boton.classList.toggle("activo", est.reproduciendo);
}

export default function (componente) {
  const { data, parentElement } = componente;
  const raiz = parentElement.querySelector(".simulador");
  if (!raiz || !data) return;

  let est = ESTADO.get(parentElement);
  if (!est || est.id !== data.id) {
    if (est) {
      cancelAnimationFrame(est.cuadro);
      if (est.observador) est.observador.disconnect();
    }
    est = { id: data.id, t: 0, reproduciendo: false, cuadro: 0, ultimo: 0, k: -2, geom: null, ancho: 0 };
    ESTADO.set(parentElement, est);
    construirContadores(raiz, data);
    raiz.querySelector(".reiniciar").textContent = data.textos.reiniciar;
    raiz.querySelector(".leyenda").innerHTML = data.orden.map((m) => {
      const info = data.estilo_modelos[m];
      return `<span><svg width="30" height="10"><line x1="0" x2="30" y1="5" y2="5" stroke="${info.color}" stroke-width="2.6" stroke-dasharray="${TRAZOS[info.linea] || ""}"/></svg>${info.nombre}</span>`;
    }).join("") + `<span class="nota-curva">${data.textos.nota_curva}</span>`;

    const redibujar = () => {
      const ancho = Math.floor(raiz.querySelector(".grafica").clientWidth);
      if (ancho > 0 && ancho !== est.ancho) {
        est.ancho = ancho;
        est.geom = dibujarGrafica(raiz, data, ancho);
        actualizar(raiz, data, est);
      }
    };
    est.observador = new ResizeObserver(redibujar);
    est.observador.observe(raiz.querySelector(".grafica"));
    redibujar();
  }

  const paso = (ahora) => {
    if (!est.reproduciendo) return;
    const dt = Math.min(0.25, (ahora - est.ultimo) / 1000);
    est.ultimo = ahora;
    est.t = Math.min(data.total, est.t + (dt * data.total) / data.duracion);
    if (est.t >= data.total) est.reproduciendo = false;
    actualizar(raiz, data, est);
    if (est.reproduciendo) est.cuadro = requestAnimationFrame(paso);
  };

  raiz.querySelector(".reproducir").onclick = () => {
    if (est.reproduciendo) {
      est.reproduciendo = false;
      cancelAnimationFrame(est.cuadro);
    } else {
      if (est.t >= data.total) est.t = 0;
      est.reproduciendo = true;
      est.ultimo = performance.now();
      est.cuadro = requestAnimationFrame(paso);
    }
    actualizar(raiz, data, est);
  };
  raiz.querySelector(".reiniciar").onclick = () => {
    est.reproduciendo = false;
    cancelAnimationFrame(est.cuadro);
    est.t = 0;
    est.k = -2;
    actualizar(raiz, data, est);
  };

  actualizar(raiz, data, est);

  return () => {
    cancelAnimationFrame(est.cuadro);
    if (est.observador) est.observador.disconnect();
    ESTADO.delete(parentElement);
  };
}
