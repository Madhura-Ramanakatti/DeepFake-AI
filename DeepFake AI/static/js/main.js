document.addEventListener("DOMContentLoaded", () => {
    console.log("DeepFake AI homepage loaded successfully.");

    const featureLinks = document.querySelectorAll(
        'a[href="#features"]'
    );

    featureLinks.forEach((link) => {
        link.addEventListener("click", () => {
            const features = document.getElementById("features");

            if (features) {
                features.scrollIntoView({
                    behavior: "smooth"
                });
            }
        });
    });
});