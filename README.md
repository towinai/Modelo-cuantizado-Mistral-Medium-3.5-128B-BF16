---
base_model: mistralai/Mistral-Medium-3.5-128B-FP8  # verificar el ID exacto del repo original
library_name: transformers
pipeline_tag: image-text-to-text
license: other  # completar license_name y license_link con la licencia del modelo original de Mistral AI
language:
  - multilingual
tags:
  - mistral
  - mistral3
  - bf16
  - dequantized
  - fp8-to-bf16
  - vision
---

# Mistral-Medium-3.5-128B-BF16

Versión **BF16** de Mistral Medium 3.5 (128B), obtenida mediante **descuantización** de los pesos originales en FP8 (E4M3).

**Descuantización FP8 → BF16 por:** Erik Crespo Pera

> Este repositorio no es un modelo nuevo ni ha sido reentrenado. Contiene los mismos pesos del modelo original, reescalados y guardados en BF16.

## ¿Qué significa esta descuantización?

Los pesos originales se distribuyen en FP8 (E4M3) con un factor de escala por canal. Descuantizar consiste en multiplicar cada peso por su escala y guardar el resultado en BF16. Esto no añade información: la precisión que se perdió al cuantizar a FP8 no se recupera. Lo que sí aporta:

- Un punto de partida en BF16, formato estándar para fine-tuning, fusión de modelos y cuantización posterior (por ejemplo, a INT4), sin depender de kernels FP8.
- Compatibilidad con hardware y frameworks que no tienen soporte nativo para FP8.
- Un redondeo mínimo en la conversión. El escalado se hace en FP32 y el único redondeo es a BF16 (8 bits significativos frente a 4 de FP8 E4M3), así que el error añadido es del orden de 2⁻⁸ por peso, unas 16 veces menor que el de la cuantización original.

## Especificaciones

| Parámetro | Valor |
|---|---|
| Arquitectura | `Mistral3ForConditionalGeneration` (texto + visión) |
| Parámetros | ~128B |
| Capas de texto | 88 |
| Dimensión oculta | 12 288 |
| Dimensión de la FFN | 28 672 |
| Cabezas de atención | 96 (8 de clave/valor, GQA) |
| Dimensión por cabeza | 128 |
| Vocabulario | 131 072 |
| Contexto máximo | 262 144 tokens (YaRN, factor 64) |
| RoPE theta | 1 000 000 |
| Encoder de visión | Pixtral: 48 capas, dimensión 1664, parches de 14 px, imágenes de hasta 1540 px |
| Tipo de datos | BF16 |

## Proceso de descuantización

1. Lee el índice de shards y reparte los archivos entre hasta 4 GPU CUDA en round-robin. Cada GPU procesa su shard y devuelve el resultado a CPU para guardarlo.
2. Para cada tensor en `float8_e4m3fn`, busca su escala (`*.weight_scale`) y calcula `peso × escala` en FP32, guardando el resultado en BF16.
3. Los tensores FP8 sin escala asociada se convierten directamente a BF16. El resto de tensores se copia sin cambios.
4. Se descartan las escalas auxiliares (`weight_scale`, `input_scale`, `weight_scale_inv`). Los nombres de tensores y de shards se mantienen.
5. Se actualiza `config.json` (`dtype: bfloat16`, sin `quantization_config`) y se copian el tokenizador, la plantilla de chat y la configuración del procesador.

## Uso

Los pesos ocupan unos 256 GB en BF16 (128B parámetros × 2 bytes), sin contar la caché KV, así que normalmente hace falta repartir el modelo entre varias GPU.

```python
import torch
from transformers import AutoProcessor, AutoModelForImageTextToText

model_id = "<usuario>/Mistral-Medium-3.5-128B-BF16"

processor = AutoProcessor.from_pretrained(model_id)
model = AutoModelForImageTextToText.from_pretrained(
    model_id,
    dtype=torch.bfloat16,
    device_map="auto",
)

messages = [{"role": "user", "content": "Explica en dos frases qué es la cuantización."}]
inputs = processor.apply_chat_template(
    messages,
    add_generation_prompt=True,
    tokenize=True,
    return_dict=True,
    return_tensors="pt",
).to(model.device)

output = model.generate(**inputs, max_new_tokens=256)
print(processor.batch_decode(output[:, inputs["input_ids"].shape[1]:], skip_special_tokens=True)[0])
```

## Limitaciones

- La calidad es la del modelo original en FP8. La conversión no mejora su rendimiento.
- Ocupa aproximadamente el doble de memoria que la versión FP8.
- Hereda las limitaciones y sesgos del modelo original.

## Créditos y licencia

- **Modelo original:** Mistral AI (Mistral Medium 3.5).
- **Descuantización FP8 → BF16:** Erik Crespo Pera.
- **Licencia:** [completar con la licencia del modelo original]. Los pesos se distribuyen bajo los términos de esa licencia.
