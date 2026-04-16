function detectEmotion() {
    const imgInput = document.getElementById('imageUpload');
    const imagePreview = document.getElementById('imagePreview');
    const resultDiv = document.getElementById('result');

    if (imgInput.files.length > 0) {
        const img = document.createElement('img');
        img.src = URL.createObjectURL(imgInput.files[0]);
        imagePreview.innerHTML = '';
        imagePreview.appendChild(img);

        // Simulate emotion detection
        const emotions = ["Happy", "Sad", "Angry", "Surprised", "Neutral"];
        const randomEmotion = emotions[Math.floor(Math.random() * emotions.length)];
        resultDiv.textContent = `Detected Emotion: ${randomEmotion}`;
    } else {
        alert("Please upload an image first.");
    }
}
