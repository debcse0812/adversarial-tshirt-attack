let video = document.getElementById("video")
let canvas = document.getElementById("canvas")

// -------- IMAGE UPLOAD --------
function uploadFile(){
    let file = document.getElementById("fileInput").files[0]

    if(!file){
        alert("Select image")
        return
    }

    let formData = new FormData()
    formData.append("file", file)

    fetch("/predict", {
        method:"POST",
        body:formData
    })
    .then(res => res.json())
    .then(showResult)
}

// -------- START CAMERA --------
function startCamera(){
    navigator.mediaDevices.getUserMedia({ video:true })
    .then(stream => {
        video.srcObject = stream
    })
}

// -------- STOP CAMERA --------
function stopCamera(){
    let stream = video.srcObject
    let tracks = stream.getTracks()

    tracks.forEach(track => track.stop())
    video.srcObject = null
}

// -------- CAPTURE + DETECT --------
function captureFrame(){
    let ctx = canvas.getContext("2d")
    ctx.drawImage(video, 0, 0, canvas.width, canvas.height)

    let image = canvas.toDataURL("image/jpeg")

    fetch("/predict_frame", {
        method:"POST",
        headers:{"Content-Type":"application/json"},
        body:JSON.stringify({image:image})
    })
    .then(res => res.json())
    .then(showResult)
}

// -------- SAVE DATASET --------
function saveFrame(){
    let ctx = canvas.getContext("2d")
    ctx.drawImage(video, 0, 0, canvas.width, canvas.height)

    let image = canvas.toDataURL("image/jpeg")

    fetch("/save_frame", {
        method:"POST",
        headers:{"Content-Type":"application/json"},
        body:JSON.stringify({image:image})
    })
    .then(res => res.json())
    .then(data => alert(data.message))
}

// -------- SHOW RESULT --------
function showResult(data){
    document.getElementById("outputImage").src = data.image
    document.getElementById("outputImage").style.display = "block"

    document.getElementById("jsonOutput").innerText =
        JSON.stringify(data.predictions, null, 2)

    document.getElementById("summary").innerText = data.summary

    let adv = data.predictions.some(p => p.class === "person_adv")
    if(adv){
        alert("⚠️ Adversarial Detected!")
    }
}