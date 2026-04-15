from flask import Flask, request, jsonify, render_template_string
import sys
import os

# Tambahkan path ke root project
sys.path.append(os.path.dirname(os.path.dirname(__file__)))

# Import fungsi dari dss_optimizer_v2
from dss_optimizer_v2 import hitung_dss  # Sesuaikan dengan fungsi Anda

app = Flask(__name__)

@app.route('/')
def index():
    with open('templates/index.html', 'r') as f:
        return render_template_string(f.read())

@app.route('/api/hitung', methods=['POST'])
def hitung():
    data = request.json
    result = hitung_dss(data)  # Sesuaikan dengan fungsi Anda
    return jsonify(result)

# Handler untuk Netlify Functions
def handler(event, context):
    return app(event, context)