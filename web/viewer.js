import * as THREE from "three";
import { OrbitControls } from "three/addons/controls/OrbitControls.js";
import { GLTFLoader } from "three/addons/loaders/GLTFLoader.js";

// Scene setup
const scene = new THREE.Scene();
scene.background = new THREE.Color(0x1a1a1a);

const camera = new THREE.PerspectiveCamera(45, window.innerWidth / window.innerHeight, 0.1, 100);
camera.position.set(2.5, 1.8, 2.5);
camera.lookAt(0, 0, 0);

const renderer = new THREE.WebGLRenderer({ antialias: true });
renderer.setSize(window.innerWidth, window.innerHeight);
renderer.setPixelRatio(window.devicePixelRatio);
document.body.appendChild(renderer.domElement);

// Controls
const controls = new OrbitControls(camera, renderer.domElement);
controls.enableDamping = true;
controls.dampingFactor = 0.1;
controls.autoRotate = true;
controls.autoRotateSpeed = 2.0;
controls.target.set(0, 0, 0);
controls.update();

// Lighting
const ambientLight = new THREE.AmbientLight(0xffffff, 0.5);
scene.add(ambientLight);

const directionalLight = new THREE.DirectionalLight(0xffffff, 0.8);
directionalLight.position.set(5, 8, 5);
scene.add(directionalLight);

const fillLight = new THREE.DirectionalLight(0x8888ff, 0.3);
fillLight.position.set(-5, 3, -5);
scene.add(fillLight);

// Grid
const gridHelper = new THREE.GridHelper(4, 10, 0x444444, 0x333333);
gridHelper.position.y = -1.1;
scene.add(gridHelper);

// Loading
const loadingEl = document.getElementById('loading');
let currentModel = null;
const loader = new GLTFLoader();

function loadMesh(url) {
    loadingEl.style.display = 'block';
    loadingEl.textContent = '⏳ Loading mesh...';

    if (currentModel) {
        scene.remove(currentModel);
        currentModel = null;
    }

    loader.load(
        url,
        (gltf) => {
            const model = gltf.scene;
            model.scale.set(1, 1, 1);
            model.position.set(0, 0, 0);

            const box = new THREE.Box3().setFromObject(model);
            const center = box.getCenter(new THREE.Vector3());
            const size = box.getSize(new THREE.Vector3());
            const maxDim = Math.max(size.x, size.y, size.z);
            if (maxDim > 0) {
                const scale = 1.5 / maxDim;
                model.scale.set(scale, scale, scale);
                model.position.sub(center.clone().multiplyScalar(scale));
            }

            scene.add(model);
            currentModel = model;
            loadingEl.style.display = 'none';

            controls.autoRotate = true;
            setTimeout(() => { controls.autoRotate = false; }, 3000);
        },
        (xhr) => {
            const progress = (xhr.loaded / xhr.total * 100);
            if (progress < 100) {
                loadingEl.textContent = `⏳ Loading... ${Math.round(progress)}%`;
            }
        },
        (error) => {
            console.error('Error:', error);
            loadingEl.textContent = '❌ Failed to load mesh';
            loadingEl.style.color = '#ff4444';
            setTimeout(() => { loadingEl.style.display = 'none'; }, 3000);
        }
    );
}

// Load default mesh
loadMesh('/meshes/generated_improved_0.glb');

// Mesh selector
document.getElementById('mesh-select').addEventListener('change', (e) => {
    loadMesh(e.target.value);
});

// Generate new shape
document.getElementById('btn-generate').addEventListener('click', async () => {
    loadingEl.textContent = '⏳ Generating new shape...';
    loadingEl.style.display = 'block';
    loadingEl.style.color = '#ffffff';

    try {
        const response = await fetch('/api/generate', { method: 'POST' });
        const data = await response.json();
        if (data.mesh_url) {
            loadMesh(data.mesh_url);
            const select = document.getElementById('mesh-select');
            const option = document.createElement('option');
            option.value = data.mesh_url;
            option.textContent = 'Latest Generated';
            select.add(option, 0);
            select.value = data.mesh_url;
        }
    } catch (error) {
        console.error('Generation failed:', error);
        loadingEl.textContent = '❌ Generation failed';
        loadingEl.style.color = '#ff4444';
        setTimeout(() => { loadingEl.style.display = 'none'; }, 3000);
    }
});

// Reset view
document.getElementById('btn-reset').addEventListener('click', () => {
    camera.position.set(2.5, 1.8, 2.5);
    controls.target.set(0, 0, 0);
    controls.update();
});

// Resize
window.addEventListener('resize', () => {
    camera.aspect = window.innerWidth / window.innerHeight;
    camera.updateProjectionMatrix();
    renderer.setSize(window.innerWidth, window.innerHeight);
});

// Animation
function animate() {
    requestAnimationFrame(animate);
    controls.update();
    renderer.render(scene, camera);
}
animate();

console.log('🚀 3D Viewer ready!');