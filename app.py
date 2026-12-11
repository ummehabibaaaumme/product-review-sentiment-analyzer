"""Entry point and website shell.

Run with:  streamlit run app.py

This file draws everything that is shared by all pages: the browser tab
settings, the theme, the top navigation bar and the footer. The content of each
page lives in the files inside the pages folder.
"""

import streamlit as st

from utils import apply_custom_style, build_pages, site_footer


st.set_page_config(
    page_title="Review Analytics",
    page_icon=":material/insights:",
    layout="wide",
    initial_sidebar_state="collapsed",
)

pages = build_pages()

# "hidden" turns off Streamlit's own menu. The header in utils.py is the navigation.
current_page = st.navigation(pages, position="hidden")

apply_custom_style(current_page)   # theme + sticky top navigation bar
current_page.run()                 # the selected page
site_footer()                      # shared footer