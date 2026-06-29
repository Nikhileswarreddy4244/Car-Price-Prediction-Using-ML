document.addEventListener('DOMContentLoaded', () => {
    const form = document.getElementById('valuation-form');
    
    // Result panels
    const placeholderPanel = document.getElementById('result-placeholder');
    const loaderPanel = document.getElementById('result-loader');
    const contentPanel = document.getElementById('result-content');
    
    // Result elements
    const valRupees = document.getElementById('val-rupees');
    const valLakhs = document.getElementById('val-lakhs');
    const valDeprecation = document.getElementById('val-deprecation');
    const valAge = document.getElementById('val-age');
    
    form.addEventListener('submit', async (e) => {
        e.preventDefault();
        
        // Show loader, hide others
        placeholderPanel.classList.add('hidden');
        contentPanel.classList.add('hidden');
        loaderPanel.classList.remove('hidden');
        
        // Gather form data
        const formData = new FormData(form);
        const requestData = {
            year: formData.get('year'),
            present_price: formData.get('present_price'),
            kms_driven: formData.get('kms_driven'),
            owner: formData.get('owner'),
            fuel_type: formData.get('fuel_type'),
            seller_type: formData.get('seller_type'),
            transmission: formData.get('transmission')
        };
        
        try {
            // Post data to prediction endpoint
            const response = await fetch('/predict', {
                method: 'POST',
                headers: {
                    'Content-Type': 'application/json'
                },
                body: JSON.stringify(requestData)
            });
            
            const result = await response.json();
            
            // Introduce a minor artificial delay for premium interface feel
            setTimeout(() => {
                loaderPanel.classList.add('hidden');
                
                if (result.success) {
                    // Update DOM values
                    valRupees.textContent = result.prediction_rupees;
                    valLakhs.textContent = result.prediction_lakhs;
                    valDeprecation.textContent = result.deprecation_pct;
                    valAge.textContent = `${result.car_age} ${result.car_age === 1 ? 'Year' : 'Years'}`;
                    
                    // Show result panel
                    contentPanel.classList.remove('hidden');
                } else {
                    // Reset to placeholder on error
                    placeholderPanel.classList.remove('hidden');
                    alert(result.error || 'Valuation failed. Please check inputs.');
                }
            }, 600); // 600ms delay
            
        } catch (error) {
            console.error('Error calculating valuation:', error);
            loaderPanel.classList.add('hidden');
            placeholderPanel.classList.remove('hidden');
            alert('Valuation failed due to a network error. Ensure the server is running.');
        }
    });
});
