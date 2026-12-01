"""PlantDoc: Streamlit pages using the existing Flask project's data and model."""
import base64
import logging
import threading
from html.parser import HTMLParser
from pathlib import Path

import streamlit as st
from PIL import Image
from app import decode_image, MAX_PIXELS
from diseases import PLANTS

ROOT = Path(__file__).resolve().parent
st.set_page_config(page_title='PlantDoc', page_icon='🌿', layout='wide')


@st.cache_resource
def get_lock():
    return threading.Lock()


@st.cache_resource
def get_predictor():
    from inference import Predictor
    return Predictor()


def navigate(page, plant=None):
    st.session_state['page'] = page
    if plant is not None:
        st.session_state['selected_plant'] = plant


def clear_result():
    st.session_state.pop('result', None)


class Node:
    def __init__(self, tag='', attrs=()):
        self.tag, self.attrs, self.children = tag, dict(attrs), []

    def text(self):
        return ' '.join(' '.join(c.text() if isinstance(c, Node) else c
                                for c in self.children).split())

    def find(self, css=None, tag=None):
        found = []
        for child in self.children:
            if isinstance(child, Node):
                if ((css is None or css in child.attrs.get('class', '').split())
                        and (tag is None or child.tag == tag)):
                    found.append(child)
                found.extend(child.find(css, tag))
        return found


class PolicyParser(HTMLParser):
    """Read existing card text, without executing template HTML or JavaScript."""
    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.root = Node()
        self.stack = [self.root]

    def handle_starttag(self, tag, attrs):
        node = Node(tag, attrs)
        self.stack[-1].children.append(node)
        if tag not in {'area', 'base', 'br', 'col', 'embed', 'hr', 'img', 'input',
                       'link', 'meta', 'param', 'source', 'track', 'wbr'}:
            self.stack.append(node)

    def handle_endtag(self, tag):
        for index in range(len(self.stack)-1, 0, -1):
            if self.stack[index].tag == tag:
                del self.stack[index:]
                break

    def handle_data(self, data):
        self.stack[-1].children.append(data)


def first_text(node, css=None, tag=None):
    found = node.find(css, tag)
    return found[0].text() if found else ''


def plant_cards():
    columns = st.columns(3)
    for index, (key, plant) in enumerate(PLANTS.items()):
        with columns[index % 3].container(border=True):
            st.subheader(f"{plant['emoji']} {plant['name']}")
            st.write(plant['description'])
            st.caption(f"{len(plant['diseases'])} conditions covered")
            st.button('View plant details', key=f'plant_{key}',
                      on_click=navigate, args=('Plant Details', key))


def render_result(result):
    st.divider()
    st.subheader('Analysis results')
    if result['uncertain']:
        st.warning('Uncertain — no diagnosis or disease-specific treatment suggested.')
    else:
        st.success(result['predictions'][0]['display_name'])
    st.caption(result['disclaimer'])
    for prediction in result['predictions']:
        score = prediction['confidence']
        st.progress(min(1.0, max(0.0, score / 100)),
                    text=f"{prediction['display_name']} — {score:.2f}% model score")
    original, heatmap = st.columns(2)
    original.image(base64.b64decode(result['original']),
                   caption='Image crop analyzed', width=300)
    if result.get('gradcam'):
        heatmap.image(base64.b64decode(result['gradcam']),
                      caption='Model attention—not confirmed disease boundaries', width=300)
    else:
        heatmap.info(result.get('heatmap_message', 'Heatmap unavailable for this result.'))
    info = result.get('disease_info')
    if info:
        for field in ('symptoms', 'cause', 'treatment', 'prevention'):
            st.markdown(f'**{field.title()}**')
            st.write(info[field])


def detect_page():
    st.title('🔍 Detect Disease')
    st.warning('Experimental demo. Confirm results with an agricultural expert before treatment.')
    uploaded = st.file_uploader('Choose a JPEG or PNG leaf photo', type=['jpg', 'jpeg', 'png'],
                                key='leaf_upload', on_change=clear_result)
    st.caption(f'Maximum: 10 MB and {MAX_PIXELS // 1_000_000} megapixels. Use a clear photo of a supported leaf.')
    if st.button('Analyze leaf', type='primary', disabled=uploaded is None):
        clear_result()
        lock = get_lock()
        if not lock.acquire(blocking=False):
            st.info('Another image is being analyzed. Try again shortly.')
        else:
            image = None
            try:
                uploaded.seek(0)
                try:
                    image = decode_image(uploaded)
                except (ValueError, OSError, SyntaxError, Image.DecompressionBombError,
                        Image.DecompressionBombWarning):
                    st.error('Invalid or oversized image. Try a smaller JPEG or PNG.')
                    st.stop()
                with st.spinner('Loading the model and analyzing your image…'):
                    st.session_state['result'] = get_predictor().predict(image)
            except Exception:
                logging.exception('Streamlit analysis failed')
                st.error('Analysis failed. Check the terminal or cloud logs for details.')
            finally:
                if image is not None:
                    image.close()
                lock.release()
    if 'result' in st.session_state:
        render_result(st.session_state['result'])


def policies_page():
    st.title('🇮🇳 Government Policies')
    st.caption('Content carried over from your existing policies page. Confirm current eligibility, amounts and contact details with the relevant government department.')
    path = ROOT / 'templates' / 'policies.html'
    if not path.exists():
        st.error('Missing templates/policies.html. Keep the templates folder alongside this file.')
        return
    parser = PolicyParser()
    parser.feed(path.read_text(encoding='utf-8-sig'))
    cards = parser.root.find('policy-card')
    categories = sorted({card.attrs.get('data-category', 'general') for card in cards})
    selected = st.selectbox('Filter schemes', ['All'] + categories,
                            format_func=lambda value: value.title())
    columns = st.columns(2)
    visible = [card for card in cards if selected == 'All' or card.attrs.get('data-category', 'general') == selected]
    for index, card in enumerate(visible):
        with columns[index % 2].container(border=True):
            st.subheader(first_text(card, tag='h3'))
            st.caption(first_text(card, 'hindi-name'))
            st.write(first_text(card, tag='p'))
            for row in card.find('detail-row'):
                st.markdown(f"**{first_text(row, 'detail-label')}:** {first_text(row, 'detail-value')}")
            st.caption(first_text(card, 'benefit-badge'))
    st.subheader('Helplines from the original page')
    for card in parser.root.find('helpline-card'):
        st.write(f"{first_text(card, 'name')}: {first_text(card, 'number')}")


st.sidebar.title('🌿 PlantDoc')
page = st.sidebar.radio('Navigation', ['Home', 'Detect Disease', 'Plant Encyclopedia',
                                      'Plant Details', 'Government Policies'], key='page')
st.sidebar.caption('38 plant/condition classes · 14 supported plants')

if page == 'Home':
    st.title('🌿 PlantDoc')
    st.header('Explore plant health, one leaf at a time')
    st.write('Analyze a leaf image, browse plant conditions, and explore farming support information.')
    st.button('Analyze a leaf', type='primary', on_click=navigate, args=('Detect Disease',))
    st.info('Experimental model suggestions. Accuracy on real-world photos has not been established.')
    a, b, c = st.columns(3)
    a.metric('Supported plants', len(PLANTS))
    b.metric('Plant / condition classes', sum(len(p['diseases']) for p in PLANTS.values()))
    c.metric('Suggestions per image', 3)
    st.subheader('How it works')
    st.write('Upload a leaf photo → model analysis → review suggestions and available heatmap → confirm before treatment.')
    st.subheader('Supported plants')
    plant_cards()
    st.button('Explore government policies', on_click=navigate, args=('Government Policies',))
elif page == 'Detect Disease':
    detect_page()
elif page == 'Plant Encyclopedia':
    st.title('🌱 Plant Encyclopedia')
    plant_cards()
elif page == 'Plant Details':
    key = st.selectbox('Choose a plant', list(PLANTS), key='selected_plant',
                       format_func=lambda key: f"{PLANTS[key]['emoji']} {PLANTS[key]['name']}")
    plant = PLANTS[key]
    st.title(f"{plant['emoji']} {plant['name']}")
    st.write(plant['description'])
    st.caption('Reference information, not a diagnosis. Confirm treatment suitability with an agricultural expert.')
    for disease in plant['diseases'].values():
        with st.expander(disease['name']):
            for field in ('symptoms', 'cause', 'treatment', 'prevention'):
                st.markdown(f'**{field.title()}**')
                st.write(disease[field])
    st.button('Back to encyclopedia', on_click=navigate, args=('Plant Encyclopedia',))
elif page == 'Government Policies':
    policies_page()

st.divider()
st.caption('PlantDoc · Experimental plant-health information')
