import pytest
from PIL import Image
from nclm.perception.image_adapter import load_pil_image, ImageInputError

def test_pil_adapter_normalizes_square():
    item=load_pil_image(Image.new("RGB",(80,40),"white"))
    assert item.pixels.shape==(32,32)
    assert item.percept.modality=="image"

def test_bad_extension_rejected(tmp_path):
    p=tmp_path/"bad.txt"; p.write_text("x")
    with pytest.raises(ImageInputError):
        from nclm.perception.image_adapter import load_image
        load_image(p)
