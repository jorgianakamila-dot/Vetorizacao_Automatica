import streamlit as st
import pandas as pd
from PIL import Image
import numpy as np
from streamlit_drawable_canvas import st_canvas
import cv2
from sklearn.ensemble import RandomForestClassifier
import io

st.set_page_config(page_title="Vetorização de Imagens de Satélite", layout="wide")

st.title("Vetorização Automática de Feições")
st.write("Carregue uma imagem, selecione uma amostra da feição e replique para o restante da imagem.")

# Barra lateral para configurações
with st.sidebar:
    st.header("Configurações")
    drawing_mode = st.selectbox(
        "Ferramenta de Seleção:", ("rect", "polygon")
    )
    stroke_width = st.slider("Largura do traço: ", 1, 25, 3)

uploaded_file = st.sidebar.file_uploader("Escolha uma imagem de satélite", type=["png", "jpg", "jpeg", "tif", "tiff"])

if uploaded_file is not None:
    # Abrir a imagem
    bg_image = Image.open(uploaded_file).convert("RGB")
    width, height = bg_image.size

    # Redimensionar para exibição se for muito grande
    max_width = 800
    if width > max_width:
        ratio = max_width / width
        display_width = max_width
        display_height = int(height * ratio)
    else:
        display_width = width
        display_height = height

    st.subheader("Selecione a feição de interesse")

    # Criar o canvas
    canvas_result = st_canvas(
        fill_color="rgba(255, 165, 0, 0.3)",  # Cor de preenchimento fixa com transparência
        stroke_width=stroke_width,
        background_image=bg_image.resize((display_width, display_height)),
        update_streamlit=True,
        height=display_height,
        width=display_width,
        drawing_mode=drawing_mode if drawing_mode != "polygon" else "path",
        key="canvas",
    )

    if canvas_result.json_data is not None:
        objects = canvas_result.json_data["objects"]
        if len(objects) > 0:
            st.write(f"Você selecionou {len(objects)} amostra(s).")

            if st.button("Processar e Replicar"):
                # Converter imagem PIL para numpy array
                img_array = np.array(bg_image)

                # Fator de escala entre a imagem original e o canvas
                scale_x = width / display_width
                scale_y = height / display_height

                # Criar máscara para as amostras
                mask = np.zeros((height, width), dtype=np.uint8)

                for obj in objects:
                    if obj["type"] == "rect":
                        left = int(obj["left"] * scale_x)
                        top = int(obj["top"] * scale_y)
                        w = int(obj["width"] * scale_x)
                        h = int(obj["height"] * scale_y)
                        cv2.rectangle(mask, (left, top), (left + w, top + h), 255, -1)
                    elif obj["type"] == "path":
                        path = obj["path"]
                        pts = []
                        for segment in path:
                            if segment[0] in ["M", "L"]:
                                pts.append([int(segment[1] * scale_x), int(segment[2] * scale_y)])
                        if len(pts) > 0:
                            pts = np.array(pts, np.int32)
                            pts = pts.reshape((-1, 1, 2))
                            cv2.fillPoly(mask, [pts], 255)

                # Extrair pixels da amostra (foreground)
                foreground_pixels = img_array[mask == 255]

                if len(foreground_pixels) > 0:
                    # Amostrar background (pixels fora da seleção)
                    background_mask = cv2.bitwise_not(mask)
                    background_indices = np.where(background_mask == 255)
                    num_samples = min(len(foreground_pixels), len(background_indices[0]))

                    # Selecionar índices aleatórios para o background
                    random_indices = np.random.choice(len(background_indices[0]), num_samples, replace=False)
                    bg_y = background_indices[0][random_indices]
                    bg_x = background_indices[1][random_indices]
                    background_pixels = img_array[bg_y, bg_x]

                    st.session_state['foreground_pixels'] = foreground_pixels
                    st.session_state['background_pixels'] = background_pixels
                    st.session_state['img_array'] = img_array
                    st.session_state['process_requested'] = True
                else:
                    st.error("Nenhum pixel encontrado na seleção.")
        else:
            st.warning("Por favor, desenhe uma amostra sobre a feição que deseja replicar.")

    if st.session_state.get('process_requested'):
        st.subheader("Resultado da Replicação")

        with st.spinner("Treinando modelo e gerando máscara..."):
            fg_pixels = st.session_state['foreground_pixels']
            bg_pixels = st.session_state['background_pixels']
            img_array = st.session_state['img_array']

            # Preparar dados para treinamento
            X = np.vstack([fg_pixels, bg_pixels])
            y = np.hstack([np.ones(len(fg_pixels)), np.zeros(len(bg_pixels))])

            # Treinar Random Forest
            clf = RandomForestClassifier(n_estimators=50, n_jobs=-1)
            clf.fit(X, y)

            # Predição para a imagem toda
            h, w, c = img_array.shape
            img_reshaped = img_array.reshape((-1, c))
            prediction = clf.predict(img_reshaped)

            # Remodelar de volta para o formato da imagem
            mask_result = prediction.reshape((h, w)).astype(np.uint8) * 255

            st.session_state['mask_result'] = mask_result
            st.session_state['process_requested'] = False
            st.session_state['result_ready'] = True

    if st.session_state.get('result_ready'):
        mask_result = st.session_state['mask_result']
        img_array = st.session_state['img_array']

        # Criar sobreposição (overlay)
        overlay = img_array.copy()
        # Garantir que overlay seja RGB
        if len(overlay.shape) == 2:
            overlay = cv2.cvtColor(overlay, cv2.COLOR_GRAY2RGB)

        overlay[mask_result == 255] = [255, 0, 0] # Vermelho para a feição detectada

        # Adicionar transparência
        alpha = 0.5
        result_img = cv2.addWeighted(overlay, alpha, img_array, 1 - alpha, 0)

        col1, col2 = st.columns(2)
        with col1:
            st.image(result_img, caption="Feições Detectadas (Overlay)", use_container_width=True)
        with col2:
            st.image(mask_result, caption="Máscara Binária", use_container_width=True)

        # Opção de download
        res_pil = Image.fromarray(mask_result)
        buf = io.BytesIO()
        res_pil.save(buf, format="PNG")
        byte_im = buf.getvalue()
        st.download_button(label="Baixar Máscara Binária (PNG)", data=byte_im, file_name="mascara_vetorizacao.png", mime="image/png")
else:
    st.info("Aguardando upload de imagem...")
