function uploadImage() {
    var fileInput = document.getElementById('imageUpload');
    var file = fileInput.files[0];

    if (!file) {
        alert("Please upload an image.");
        return;
    }

    var formData = new FormData();
    formData.append('image', file);

    fetch('/predict', {
        method: 'POST',
        body: formData,
    })
    .then(response => response.json())
    .then(data => {
        if (data.prediction) {
            document.getElementById('predictionResult').textContent = `Detected Emotion: ${data.prediction}`;
            document.getElementById('uploadedImage').style.display = "block";
            document.getElementById('uploadedImage').src = URL.createObjectURL(file);
        } else {
            document.getElementById('predictionResult').textContent = "Error detecting emotion.";
        }
    })
    .catch(error => {
        console.error('Error:', error);
        alert("Something went wrong!");
    });
}
