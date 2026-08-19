"""
3D Generative Shape Model - Main Demo
======================================
Generate 3D shapes from latent space and visualize in browser.
"""

import sys
import argparse
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

import torch
from flask import Flask, jsonify, request, send_from_directory
from flask_cors import CORS

from shape_gen.networks.occupancy_network import OccupancyAutoDecoder
from shape_gen.rendering.shape_generation_pipeline import generate_mesh_from_latent


def generate_shapes(n_samples: int = 3):
    """Generate new shapes from latent space."""
    print("\n" + "=" * 70)
    print("🎨 GENERATING NEW SHAPES")
    print("=" * 70)

    print("📁 Loading model...")
    checkpoint = torch.load('checkpoints/improved/best_model_improved.pt', map_location='cpu')

    model = OccupancyAutoDecoder(
        latent_dim=256,
        hidden_dim=512,
        num_frequencies=6,
        num_layers=6,
        skip_connection_at=3,
    )
    model.load_state_dict(checkpoint['model_state'])
    model.eval()
    print("✅ Model loaded (72% accuracy)")

    latent_weights = checkpoint['latent_state']['weight']
    n_latents = latent_weights.shape[0]
    print(f"✅ Found {n_latents} latent codes")

    print(f"\n🔧 Generating {n_samples} shapes...")

    for i in range(n_samples):
        print(f"\n  Shape {i+1}:")
        with torch.no_grad():
            idx1 = torch.randint(0, n_latents, (1,))
            idx2 = torch.randint(0, n_latents, (1,))

            latent1 = latent_weights[idx1].squeeze(0)
            latent2 = latent_weights[idx2].squeeze(0)

            alpha = torch.rand(1) * 0.7 + 0.15
            latent = alpha * latent1 + (1 - alpha) * latent2
            noise = torch.randn_like(latent) * 0.05
            latent = latent + noise

        output_path, elapsed_ms = generate_mesh_from_latent(
            occupancy_model=model,
            shape_latent=latent,
            output_filename=f"generated_{i}.glb",
            resolution=48,
            device="cpu",
            verbose=True,
        )

    print("\n" + "=" * 70)
    print("✅ Generation complete!")
    print("📁 Files: web/static/meshes/generated_*.glb")


def serve_viewer():
    """Start the web viewer server."""
    print("\n" + "=" * 70)
    print("🌐 STARTING WEB VIEWER")
    print("=" * 70)

    BASE_DIR = Path(__file__).parent.parent
    WEB_DIR = BASE_DIR / "web"
    MESHES_DIR = WEB_DIR / "static" / "meshes"

    app = Flask(__name__)
    CORS(app)

    print("📁 Loading model...")
    checkpoint = torch.load('checkpoints/improved/best_model_improved.pt', map_location='cpu')

    model = OccupancyAutoDecoder(
        latent_dim=256,
        hidden_dim=512,
        num_frequencies=6,
        num_layers=6,
        skip_connection_at=3,
    )
    model.load_state_dict(checkpoint['model_state'])
    model.eval()

    latent_weights = checkpoint['latent_state']['weight']
    n_latents = latent_weights.shape[0]
    print(f"✅ Model loaded (72% accuracy, {n_latents} latent codes)")

    @app.route('/')
    def index():
        return send_from_directory(str(WEB_DIR), 'index.html')

    @app.route('/viewer.js')
    def viewer_js():
        return send_from_directory(str(WEB_DIR), 'viewer.js')

    @app.route('/meshes/<filename>')
    def serve_mesh(filename):
        return send_from_directory(str(MESHES_DIR), filename)

    @app.route('/api/generate', methods=['POST', 'GET', 'OPTIONS'])
    def generate_new_shape():
        if request.method == 'OPTIONS':
            return '', 200

        try:
            with torch.no_grad():
                idx1 = torch.randint(0, n_latents, (1,))
                idx2 = torch.randint(0, n_latents, (1,))

                latent1 = latent_weights[idx1].squeeze(0)
                latent2 = latent_weights[idx2].squeeze(0)

                alpha = torch.rand(1) * 0.7 + 0.15
                latent = alpha * latent1 + (1 - alpha) * latent2
                noise = torch.randn_like(latent) * 0.05
                latent = latent + noise

            output_path, elapsed_ms = generate_mesh_from_latent(
                occupancy_model=model,
                shape_latent=latent,
                output_filename="latest.glb",
                resolution=48,
                device="cpu",
                verbose=False,
            )

            return jsonify({
                "mesh_url": "/meshes/latest.glb",
                "generation_time_ms": elapsed_ms,
                "success": True
            })
        except Exception as e:
            print(f"Error: {e}")
            import traceback
            traceback.print_exc()
            return jsonify({"success": False, "error": str(e)}), 500

    print("\n🚀 Server running at http://localhost:8000")
    print("Press Ctrl+C to stop")
    app.run(host='0.0.0.0', port=8000, debug=False)


def main():
    parser = argparse.ArgumentParser(description='3D Generative Shape Model Demo')
    parser.add_argument('--generate', action='store_true', help='Generate new shapes')
    parser.add_argument('--serve', action='store_true', help='Start web viewer')
    parser.add_argument('--all', action='store_true', help='Generate and serve (default)')

    args = parser.parse_args()

    if not any([args.generate, args.serve]):
        args.all = True

    if args.all or args.generate:
        generate_shapes(n_samples=3)

    if args.all or args.serve:
        serve_viewer()


if __name__ == "__main__":
    main()