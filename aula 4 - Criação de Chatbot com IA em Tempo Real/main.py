# titulo
# input do chat
# a cada mensagem enviada:
    # mostrar a mensagem que o usuario enviou no chat
    # enviar essa mensagem para a IA responder
    # aparece na tela a resposta da IA

# principais ferramentas para crianção de sites e sistemas são as frameworks:
# django - backend
# flask - backend
# fastapi - backend
# streamlit - frontend e backend

# Pesquisar depois no youtube: Deploy streamlit hashtag para ver a aula em que o lira ensina a como fazer o deploy do streamlit na nuvem e rodar o código no automático sem precisar rodar no pc
# python -m streamlit run "c:\Users\PC\OneDrive\Área de Trabalho\Programação\Hashtag\Python\Jornada Hashtag\aula 4 - Criação de Chatbot com IA em Tempo Real\main.py"

import streamlit as st
from openai import OpenAI
import os

modelo = OpenAI(api_key=os.environ["OPENAI_API_KEY"])

st.write("### Atendimento Modo Avião") # markdown

# session_state = memoria do streamlit
if not "lista_mensagens" in st.session_state:
    st.session_state["lista_mensagens"] = []

# adicionar uma mensagem
# st.session_state["lista_mensagens"].append(mensagem)

# exibir o histórico de mensagens (session_state funciona como um cookie do seu navegador que nada mais é do que uma lista de mensagens salvas no seu pc)
for mensagem in st.session_state["lista_mensagens"]:
    role = mensagem["role"]
    content = mensagem["content"]
    st.chat_message(role).write(content)

mensagem_usuario = st.chat_input("Escreva sua mensagem aqui")

if mensagem_usuario:
    # user -> ser humano
    # assistant -> inteligencia artificial
    st.chat_message("user").write(mensagem_usuario)
    mensagem = {"role": "user", "content": mensagem_usuario}
    st.session_state["lista_mensagens"].append(mensagem)

    # resposta da IA
    resposta_modelo = modelo.chat.completions.create(
        messages=st.session_state["lista_mensagens"],
        model="gpt-5.2"
    )
    
    resposta_ia = resposta_modelo.choices[0].message.content

    # exibir a resposta da IA na tela
    st.chat_message("assistant").write(resposta_ia)
    mensagem_ia = {"role": "assistant", "content": resposta_ia}
    st.session_state["lista_mensagens"].append(mensagem_ia)


