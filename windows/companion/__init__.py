import os

# Ссылки в кэше моделей не открываются у программы, которую запустил установщик, см. models.py.
# huggingface_hub читает переменную при импорте, поэтому она стоит здесь, раньше всех модулей
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS", "1")
