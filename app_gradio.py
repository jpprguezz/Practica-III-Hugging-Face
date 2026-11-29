import gradio as gr

from transformers import pipeline


ROBERTUITO = "pysentimiento/robertuito-sentiment-analysis"
DEBERTA = "MoritzLaurer/mDeBERTa-v3-base-mnli-xnli"
TRADUCTOR = "Helsinki-NLP/opus-mt-es-en"
VOZ = "facebook/mms-tts-spa"

DEPARTAMENTOS = ["Limpieza", "Obras", "Policía Local", "Alumbrado"]
NOMBRES_SENTIMIENTO = {"NEG": "Negativo", "NEU": "Neutro", "POS": "Positivo"}


def comprobar_texto(texto):
    texto = texto.strip()
    if not texto:
        raise gr.Error("Escribe aquí tu incidencia.")
    if len(texto) > 400:
        raise gr.Error("Escribe un texto de hasta 400 caracteres.")
    return texto


def revisar_incidencia(texto, opciones):
    texto = comprobar_texto(texto)
    if len(opciones) < 2:
        raise gr.Error("Selecciona al menos dos departamentos.")

    resultado = clasificador(
        texto, opciones, hypothesis_template="Esta incidencia corresponde a {}."
    )
    area = resultado["labels"][0]

    resultado = analizador(texto, truncation=True)
    tono = NOMBRES_SENTIMIENTO[resultado[0]["label"]]

    resumen = f"Departamento sugerido: {area}. Tono del mensaje: {tono}."
    return area, tono, generar_audio(resumen)


def preparar_aviso(texto, incluir_audio):
    texto = comprobar_texto(texto)
    resultado = traductor(texto, max_new_tokens=256)
    ingles = resultado[0]["translation_text"]

    audio = None
    if incluir_audio:
        audio = generar_audio(texto)
    return ingles, audio


def generar_audio(texto):
    resultado = voz(texto)
    frecuencia = resultado["sampling_rate"]
    muestras = resultado["audio"].squeeze()
    return frecuencia, muestras


with gr.Blocks(title="Ayuntamiento de Monzalbarba", theme=gr.themes.Soft()) as demo:
    gr.Markdown("# Ayuntamiento de Monzalbarba\nDemo de atención vecinal y avisos municipales")

    with gr.Tab("Incidencias vecinales"):
        incidencia = gr.Textbox(
            label="Describe la incidencia", lines=3,
            placeholder="Introduce tu incidencia",
        )
        opciones = gr.CheckboxGroup(
            DEPARTAMENTOS, value=DEPARTAMENTOS, label="Departamentos"
        )
        revisar = gr.Button("Analizar incidencia", variant="primary")
        with gr.Row():
            area = gr.Textbox(label="Departamento sugerido", interactive=False)
            tono = gr.Textbox(label="Tono del mensaje", interactive=False)
        resumen_audio = gr.Audio(label="Resumen en español", interactive=False)
        revisar.click(revisar_incidencia, [incidencia, opciones], [area, tono, resumen_audio])

    with gr.Tab("Avisos municipales"):
        aviso = gr.Textbox(
            label="Aviso en español", lines=3,
            placeholder="Introduce aquí el aviso que quieras comunicar",
        )
        incluir_audio = gr.Checkbox(value=True, label="Generar también audio en español")
        preparar = gr.Button("Preparar aviso", variant="primary")
        ingles = gr.Textbox(label="Traducción al inglés", interactive=False)
        aviso_audio = gr.Audio(label="Aviso leído en español", interactive=False)
        preparar.click(preparar_aviso, [aviso, incluir_audio], [ingles, aviso_audio])


if __name__ == "__main__":
    analizador = pipeline("sentiment-analysis", model=ROBERTUITO)
    clasificador = pipeline("zero-shot-classification", model=DEBERTA)
    traductor = pipeline("translation", model=TRADUCTOR)
    voz = pipeline("text-to-speech", model=VOZ)
    demo.launch(server_name="127.0.0.1", share=False)
