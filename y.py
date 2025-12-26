"""
Download installers/redistributables from official sources.
These are ALWAYS packed with UPX/NSIS/Inno Setup.
"""

PACKED_GOODWARE_SOURCES = [
    # Game Engines (Always packed)
    "https://unity.com/download",  # UnitySetup.exe (50MB+, UPX)
    "https://www.unrealengine.com/download",  # UE5 installer (70MB+)
    
    # Software Distributors
    "https://ninite.com/",  # Batch installer (creates multi-MB packed EXE)
    
    # Official Redistributables
    "https://aka.ms/vs/17/release/vc_redist.x86.exe",  # MSVC Runtime (30MB, packed)
    "https://download.microsoft.com/directx",  # DirectX (40MB+)
    
    # Open Source Installers (GitHub Releases)
    "https://github.com/notepad-plus-plus/notepad-plus-plus/releases",
    "https://github.com/audacity/audacity/releases",
    "https://github.com/GIMP/gimp/releases",
    
    # Enterprise Software Trials
    "https://www.adobe.com/downloads.html",  # Creative Cloud installer
    "https://www.autodesk.com/products/fusion-360/free-trial",
]

def download_packed_goodware(output_dir, num_samples=500):
    """
    Download ~500 packed benign executables from official sources.
    
    Target Distribution Match:
    - Size: 10-70MB (match challenge goodware)
    - Entropy: 7.5-7.9 (UPX/NSIS compression)
    - Source: Verified publishers (Microsoft, Adobe, etc.)
    """
    import requests
    from bs4 import BeautifulSoup
    
    collected = []
    
    # Example: Scrape Ninite
    ninite_apps = ['7zip', 'vlc', 'chrome', 'firefox', 'steam']
    for app in ninite_apps:
        url = f"https://ninite.com/{app}/ninite.exe"
        response = requests.get(url)
        filename = f"ninite_{app}.exe"
        with open(os.path.join(output_dir, filename), 'wb') as f:
            f.write(response.content)
        collected.append(filename)
    
    # Example: GitHub Releases
    repos = [
        "notepad-plus-plus/notepad-plus-plus",
        "audacity/audacity",
        "git-for-windows/git"
    ]
    for repo in repos:
        api_url = f"https://api.github.com/repos/{repo}/releases/latest"
        release = requests.get(api_url).json()
        for asset in release['assets']:
            if asset['name'].endswith('.exe') and asset['size'] > 5*1024*1024:  # >5MB
                download_url = asset['browser_download_url']
                response = requests.get(download_url)
                with open(os.path.join(output_dir, asset['name']), 'wb') as f:
                    f.write(response.content)
                collected.append(asset['name'])
    
    return collected