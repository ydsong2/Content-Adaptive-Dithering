[![Live Demo](https://img.shields.io/badge/●_Live_Demo-YDS.ong-06d6a0?style=for-the-badge)](https://yds.ong)

# Content-Adaptive Dithering

Standard Floyd-Steinberg error diffusion reproduces smooth shading well but
smears sharp edges (text, lines) because it spreads quantization error across
every boundary.

This project explores a content-adaptive dithering algorithm that modulates error diffusion based on local image structure. The goal is to dynamically restrict the propagation of quantization error across identified boundaries, acting more like a localized hard threshold to preserve sharp lines, while maintaining standard fractional error diffusion in flat or gradient regions.

## To reproduce results

```bash
pip install -e .
python scripts/generate_outputs.py
```
