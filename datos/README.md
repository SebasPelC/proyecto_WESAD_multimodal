# Datos

Este proyecto usa el dataset público **WESAD** (*Wearable Stress and Affect Detection*), de Schmidt et al. (2018). Los datos crudos **no se incluyen** en el repositorio: pesan cerca de 1 GB por participante y se distribuyen desde su fuente oficial.

## Descarga

1. Descargue WESAD desde la página oficial del dataset (Universität Siegen), enlazada en el artículo: [doi:10.1145/3242969.3242985](https://doi.org/10.1145/3242969.3242985).
2. Descomprima su contenido en esta carpeta, de modo que quede así:

```
datos/WESAD/
├── S2/S2.pkl
├── S3/S3.pkl
├── …
└── S17/S17.pkl      (no existe S12; S1 no forma parte del dataset)
```

## Qué se usa

- 15 participantes válidos: S2 a S17, sin S12.
- Solo el dispositivo de pecho (RespiBAN), a 700 Hz: electrocardiograma (ECG), actividad electrodérmica (EDA) y respiración (RESP).
- Etiquetas del protocolo: 1 = reposo (baseline), 2 = estrés (TSST), 3 = diversión. El problema es binario: estrés frente a reposo y diversión.

La carpeta `datos/WESAD/` está en `.gitignore` para que los datos crudos no se suban por error.
