# ===========================================
# PROYECTO DE CIENCIA DE DATOS - PREDICCIÓN DE SALARIOS.
# Kevin González Gutiérrez y Julio César Sánchez Méndez.
# 01/11/25.
# ===========================================

# === 1. IMPORTAR LIBRERÍAS ===
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import tkinter as tk
import joblib
import customtkinter as ctk
import pandas as pd
import unicodedata
import warnings


from tkinter import scrolledtext
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.decomposition import TruncatedSVD
from sklearn.linear_model import LinearRegression, RidgeCV
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor, RandomForestClassifier
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score, confusion_matrix, classification_report
from colorama import Fore, Style, init

init(autoreset=True)

def print_title(title):
    print(Fore.CYAN + "\n" + "=" * 90)
    print(Fore.YELLOW + f"{title}".center(90))
    print(Fore.CYAN + "=" * 90 + "\n")

# === NORMALIZAR TEXTO ===
def normalizar(texto):
    texto = texto.strip().lower()  # minúsculas y quitar espacios
    texto = ''.join(
        c for c in unicodedata.normalize('NFD', texto)
        if unicodedata.category(c) != 'Mn'
    )  # quitar tildes
    return texto

# === VALIDAR OPCIONES ===
def validar_opcion(respuesta, opciones):
    respuesta_norm = normalizar(respuesta)
    opciones_norm = [normalizar(op) for op in opciones]
    if respuesta_norm in opciones_norm:
        # Devolver el valor original con formato correcto
        return opciones[opciones_norm.index(respuesta_norm)]
    return None

warnings.filterwarnings("ignore", category=UserWarning, module="sklearn")

# === 2. CARGAR DATOS ===
df = pd.read_csv("C:/Users/HP/Documents/UNIVERSIDAD/NOVENO SEMESTRE/CIENCIA DE LOS DATOS/SEGUNDO PARCIAL/PROYECTO/DATOS/Salary_Data.csv")

# === 3. LIMPIEZA DE DATOS ===
df.drop_duplicates(inplace=True)
df.dropna(inplace=True)
df.columns = df.columns.str.strip().str.replace(" ", "_")

# === 4. ANÁLISIS EXPLORATORIO DE DATOS (EDA) ===
print_title("ANÁLISIS EXPLORATORIO DE DATOS (EDA).")
print_title("Primeras filas del DataFrame.")
print(df.head())

print_title("Información general del DataFrame.")
df.info()

print_title("Estadísticas descriptivas.")
print(df.describe())

print_title("Valores nulos por columna.")
print(df.isnull().sum())

# === GRÁFICOS ===
print_title("Distribución de salarios.")
plt.figure(figsize=(8,4))
sns.histplot(df['Salary'], bins=30, color='yellow', stat="density")
sns.kdeplot(df['Salary'], color='orange')
plt.title("Distribución de salarios.")
plt.show()

print_title("Salario promedio por nivel educativo.")
plt.figure(figsize=(8,4))
sns.barplot(x='Education_Level', y='Salary', data=df, estimator=np.mean, color='green')
plt.title("Salario promedio por nivel educativo.")
plt.xticks(rotation=45)
plt.show()

print_title("Mapa de correlaciones (variables numéricas).")
plt.figure(figsize=(6,4))
sns.heatmap(df.select_dtypes(include=['number']).corr(), annot=True, cmap='coolwarm')
plt.title("Mapa de correlaciones.")
plt.show()

# === 5. TRATAMIENTO DE VARIABLES CATEGÓRICAS ===
print_title("TRATAMIENTO DE VARIABLES CATEGÓRICAS.")
frecuencias = df['Job_Title'].value_counts()
otros = frecuencias[frecuencias < 50].index
df['Job_Title'] = df['Job_Title'].replace(otros, 'Other')

print(f"Se agruparon {len(otros)} categorías de 'Job_Title' poco frecuentes como 'Other'.")

# === 6. DIVISIÓN DE VARIABLES ===
print_title("DIVISIÓN DE VARIABLES EN X (características) E Y (etiqueta).")

X = df.drop("Salary", axis=1)
y = df["Salary"]

num_cols = ['Age', 'Years_of_Experience']
cat_cols = ['Gender', 'Education_Level', 'Job_Title']

print(f"Columnas numéricas: {num_cols}")
print(f"Columnas categóricas: {cat_cols}")

# === 7. PREPROCESAMIENTO ===
print_title("PREPROCESAMIENTO Y REDUCCIÓN DE DIMENSIONALIDAD (SVD).")

preprocessor = ColumnTransformer([
    ('num', StandardScaler(), num_cols),
    ('cat', OneHotEncoder(drop='first', handle_unknown='ignore', sparse_output=False), cat_cols)
])

# Transformamos para calcular componentes de SVD.
X_transformed = preprocessor.fit_transform(X)
svd_temp = TruncatedSVD(n_components=X_transformed.shape[1]-1, random_state=42)
svd_temp.fit(X_transformed)
cum_var = np.cumsum(svd_temp.explained_variance_ratio_)
n_components_svd = (cum_var < 0.95).sum() + 1

print(f"Número de componentes para explicar 95% de la varianza: {n_components_svd}")

svd = TruncatedSVD(n_components=n_components_svd, random_state=42)

# === 8. MODELOS Y BÚSQUEDA DE HIPERPARÁMETROS ===
print_title("ENTRENAMIENTO DE MODELOS Y OPTIMIZACIÓN DE HIPERPARÁMETROS.")

models = {
    "Regresión Lineal": LinearRegression(),
    "RidgeCV": RidgeCV(alphas=[0.1, 1.0, 10.0]),
    "Random Forest": RandomForestRegressor(random_state=42),
    "Gradient Boosting": GradientBoostingRegressor(random_state=42)
}

param_grids = {
    "Random Forest": {"model__n_estimators": [100, 200], "model__max_depth": [None, 10, 20]},
    "Gradient Boosting": {"model__n_estimators": [100, 200], "model__learning_rate": [0.05, 0.1], "model__max_depth": [3, 5]}
}

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
results = []

best_models = {}

for name, model in models.items():
    pipeline = Pipeline([
        ('preprocessor', preprocessor),
        ('svd', svd),
        ('model', model)
    ])
    
    if name in param_grids:
        grid = GridSearchCV(pipeline, param_grids[name], cv=5, scoring='r2', n_jobs=-1)
        grid.fit(X_train, y_train)
        best_model = grid.best_estimator_
        print(f"{Fore.GREEN}{name} - Mejor parámetro: {grid.best_params_}")
    else:
        pipeline.fit(X_train, y_train)
        best_model = pipeline
    
    best_models[name] = best_model
    
    y_pred = best_model.predict(X_test)
    mae = mean_absolute_error(y_test, y_pred)
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    r2 = r2_score(y_test, y_pred)
    results.append([name, mae, rmse, r2])
    print(f"{Fore.CYAN}{name} -> MAE: {mae:.2f}, RMSE: {rmse:.2f}, R²: {r2:.2f}")

# === 9. TABLA DE RESULTADOS ===
print_title("TABLA DE RESULTADOS DE LOS MODELOS.")

results_df = pd.DataFrame(results, columns=["Modelo", "MAE", "RMSE", "R2"])
print("Resumen de resultados:")
print(results_df)

# === 10. VISUALIZACIÓN MEJORADA DE RESULTADOS ===
print_title("VISUALIZACIÓN DE RESULTADOS Y ANÁLISIS DE IMPORTANCIA DE VARIABLES.")

# 1. Comparación de MAE, RMSE y R² entre modelos.
print_title("Comparación de MAE entre modelos.")
plt.figure(figsize=(10,5))
sns.barplot(x='Modelo', y='MAE', data=results_df, color='orange')  # color naranja
plt.title("Comparación de MAE entre modelos.")
plt.ylabel("MAE")
plt.xticks(rotation=45)
plt.show()

print_title("Comparación de RMSE entre modelos.")
plt.figure(figsize=(10,5))
sns.barplot(x='Modelo', y='RMSE', data=results_df, color='orange')  # color naranja
plt.title("Comparación de RMSE entre modelos.")
plt.ylabel("RMSE")
plt.xticks(rotation=45)
plt.show()

print_title("Comparación de R² entre modelos.")
plt.figure(figsize=(10,5))
sns.barplot(x='Modelo', y='R2', data=results_df, color='orange')  # color naranja
plt.title("Comparación de R² entre modelos.")
plt.ylabel("R²")
plt.xticks(rotation=45)
plt.show()

# 2. Importancia de características para Random Forest.
print_title("Importancia de características - Random Forest.")
rf_model = best_models['Random Forest'].named_steps['model']
feature_names_num = num_cols
feature_names_cat = best_models['Random Forest'].named_steps['preprocessor']\
                    .named_transformers_['cat'].get_feature_names_out(cat_cols)
feature_names = np.concatenate([feature_names_num, feature_names_cat])
importances = rf_model.feature_importances_
indices = np.argsort(importances)[::-1]

plt.figure(figsize=(12,6))
sns.barplot(x=importances[indices], y=feature_names[indices], color='pink')
plt.title("Importancia de características - Random Forest.")
plt.show()

# 3. Importancia de características para Gradient Boosting.
print_title("Importancia de características - Gradient Boosting.")
gb_model = best_models['Gradient Boosting'].named_steps['model']
importances_gb = gb_model.feature_importances_
indices_gb = np.argsort(importances_gb)[::-1]

plt.figure(figsize=(12,6))
sns.barplot(x=importances_gb[indices_gb], y=feature_names[indices_gb], color='pink')
plt.title("Importancia de características - Gradient Boosting.")
plt.show()

# 4. Scree plot de SVD.
print_title("Scree Plot - Varianza Acumulada (SVD).")
svd_values = best_models['Random Forest'].named_steps['svd'].explained_variance_ratio_
plt.figure(figsize=(8,4))
plt.plot(np.cumsum(svd_values), marker='o', color='navy')
plt.xlabel("Número de componentes.")
plt.ylabel("Varianza acumulada.")
plt.title("Scree Plot - TruncatedSVD.")
plt.grid(True)
plt.show()

# 5. Distribución de salarios.
print_title("Distribución general de salarios.")
plt.figure(figsize=(10,5))
sns.histplot(df['Salary'], bins=30, kde=True, color='purple')
plt.title("Distribución de salarios.")
plt.xlabel("Salario.")
plt.ylabel("Frecuencia.")
plt.show()


# === 11. MATRIZ DE CONFUSIÓN - CLASIFICACIÓN DE SALARIOS ===
print_title("MATRIZ DE CONFUSIÓN - Clasificación de rangos salariales.")

# Crear rango de salarios.
df["Salary_Range"] = pd.qcut(df["Salary"], q=3, labels=["Bajo","Medio","Alto"])
X_class = df.drop(["Salary","Salary_Range"], axis=1)
y_class = df["Salary_Range"]

# División entrenamiento/prueba.
X_train_c, X_test_c, y_train_c, y_test_c = train_test_split(X_class, y_class, test_size=0.2, random_state=42)

# Pipeline de clasificación.
clf_pipe = Pipeline([
    ('preprocessor', preprocessor),
    ('model', RandomForestClassifier(random_state=42))
])
clf_pipe.fit(X_train_c, y_train_c)
y_pred_c = clf_pipe.predict(X_test_c)

# Matriz de confusión.
cm = confusion_matrix(y_test_c, y_pred_c)
sns.heatmap(cm, annot=True, cmap="Blues", fmt="d")
plt.title("Matriz de confusión - Rangos salariales.")
plt.xlabel("Predicho.")
plt.ylabel("Real.")
plt.show()

print_title("Reporte de clasificación.")
print(classification_report(y_test_c, y_pred_c))

# === 12. GUARDAR MODELOS Y RESULTADOS ===
print_title("Modelos y resultados.")
results_df.to_csv("resultados_modelos.csv", index=False)
joblib.dump(best_models, "modelos_regresion.pkl")
joblib.dump(clf_pipe, "modelo_clasificacion.pkl")
print(Fore.GREEN + "\nModelos y resultados guardados correctamente en archivos CSV y PKL.")

# === 13. INTERFAZ DE CHAT PARA PREDICCIÓN DE SALARIO (MEJORADA) ===
class ChatSalarioApp:
    def __init__(self, root, modelos, niveles_educativos, cargos):
        self.root = root
        self.root.title("💬 Asistente de predicción de salario.")
        self.root.geometry("720x750")
        self.root.resizable(False, False)
        self.modelos = modelos
        self.respuestas = {}
        self.pregunta_idx = 0

        print_title("Iniciando interfaz de chat para predicción de salarios.")

        # === CONFIGURACIÓN DE ESTILO GLOBAL ===
        ctk.set_appearance_mode("dark")
        ctk.set_default_color_theme("blue")

        # === FRAME PRINCIPAL ===
        self.frame = ctk.CTkFrame(root, corner_radius=20)
        self.frame.pack(padx=20, pady=20, fill="both", expand=True)

        # === CAJA DE CHAT ===
        self.chat_box = ctk.CTkTextbox(
            self.frame,
            width=650,
            height=550,
            font=("Segoe UI", 13),
            corner_radius=12,
            fg_color="#f8fafc",
            text_color="#1e293b"
        )
        self.chat_box.pack(padx=10, pady=10)
        self.chat_box.configure(state="disabled")

        # === ENTRADA DE TEXTO ===
        self.entry = ctk.CTkEntry(
            self.frame,
            placeholder_text="Escribe tu respuesta y presiona Enter...",
            font=("Segoe UI", 13),
            width=650,
            height=45,
            corner_radius=12
        )
        self.entry.pack(padx=10, pady=10)
        self.entry.bind("<Return>", self.enviar_respuesta)

        # === PREGUNTAS ===
        self.generos = ["Male", "Female"]
        self.niveles_educativos = niveles_educativos
        self.cargos = cargos
        self.modelos_lista = list(modelos.keys())

        self.preguntas = [
            "👋 ¡Hola! Soy tu asistente de predicción de salario.\n\n¿Cuál es la edad del empleado?",
            "¿Cuántos años de experiencia tiene?",
            "¿Cuál es su género?",
            "¿Cuál es su nivel educativo?",
            "¿Cuál es su cargo o puesto?",
            "¿Qué modelo deseas usar?"
        ]

        self.dropdown = None  # Para dropdown dinámico
        self.mostrar_mensaje("bot", self.preguntas[self.pregunta_idx])

    # === MOSTRAR MENSAJES ===
    def mostrar_mensaje(self, remitente, texto):
        self.chat_box.configure(state="normal")
        if remitente == "bot":
            self.chat_box.insert("end", f"🤖 {texto}\n\n")
        else:
            self.chat_box.insert("end", f"🧑‍💻 {texto}\n\n")
        self.chat_box.configure(state="disabled")
        self.chat_box.yview("end")

    # === ENVIAR RESPUESTA ===
    def enviar_respuesta(self, event=None):
        respuesta = self.entry.get().strip()
        if not respuesta:
            return

        self.mostrar_mensaje("user", respuesta)
        self.entry.delete(0, "end")

        # Normalizamos respuesta a minúsculas para validaciones
        resp_lower = respuesta.lower()

        if self.pregunta_idx == 0:
            if not resp_lower.isdigit():
                self.mostrar_mensaje("bot", "⚠️ Por favor ingresa un número válido para la edad.")
                return
            edad = int(resp_lower)
            if edad < 18 or edad > 80:
                self.mostrar_mensaje("bot", "⚠️ Ingresa una edad entre 18 y 80 años.")
                return
            self.respuestas['edad'] = edad

        elif self.pregunta_idx == 1:
            if not resp_lower.isdigit():
                self.mostrar_mensaje("bot", "⚠️ Ingresa un número válido para los años de experiencia.")
                return
            experiencia = int(resp_lower)
            max_exp = self.respuestas['edad'] - 18
            if experiencia < 0 or experiencia > max_exp:
                self.mostrar_mensaje("bot", f"⚠️ La experiencia debe estar entre 0 y {max_exp} años.")
                return
            self.respuestas['experiencia'] = experiencia

        elif self.pregunta_idx == 2:  # género
            valor = validar_opcion(respuesta, self.generos)
            if not valor:
                self.mostrar_mensaje("bot", f"⚠️ Género no reconocido. Opciones válidas: {', '.join(self.generos)}")
                return
            self.respuestas['genero'] = valor

        elif self.pregunta_idx == 3:  # nivel educativo
            valor = validar_opcion(respuesta, self.niveles_educativos)
            if not valor:
                self.mostrar_mensaje("bot", f"⚠️ Nivel educativo no válido. Elige de la lista: {', '.join(self.niveles_educativos)}")
                return
            self.respuestas['educacion'] = valor

        elif self.pregunta_idx == 4:  # cargo
            valor = validar_opcion(respuesta, self.cargos)
            if not valor:
                self.mostrar_mensaje("bot", f"⚠️ Cargo no válido. Elige de la lista: {', '.join(self.cargos)}")
                return
            self.respuestas['cargo'] = valor

        elif self.pregunta_idx == 5:  # modelo
            valor = validar_opcion(respuesta, self.modelos_lista)
            if not valor:
                self.mostrar_mensaje("bot", f"⚠️ Modelo no válido. Elige de la lista: {', '.join(self.modelos_lista)}")
                return
            self.respuestas['modelo'] = valor

        self.pregunta_idx += 1

        if self.pregunta_idx < len(self.preguntas):
            self.root.after(500, lambda: self.mostrar_mensaje("bot", self.preguntas[self.pregunta_idx]))
        else:
            self.root.after(500, self.predecir_salario)

    # === PREDICCIÓN ===
    def predecir_salario(self):
        try:
            edad = int(self.respuestas['edad'])
            experiencia = float(self.respuestas['experiencia'])
        except ValueError:
            self.mostrar_mensaje("bot", "⚠️ Edad o experiencia no válidas. Intenta de nuevo.")
            return

        genero = self.respuestas['genero']
        educacion = self.respuestas['educacion']
        cargo = self.respuestas['cargo']
        modelo = self.respuestas['modelo']

        if modelo not in self.modelos:
            modelo = 'Random Forest'

        input_df = pd.DataFrame([[edad, genero, educacion, cargo, experiencia]],
                                columns=['Age', 'Gender', 'Education_Level', 'Job_Title', 'Years_of_Experience'])

        pred = self.modelos[modelo].predict(input_df)[0]
        self.mostrar_mensaje("bot", f"💰 El salario predicho con el modelo {modelo} es: ${round(pred, 2)}")
        self.root.after(1000, lambda: self.mostrar_mensaje("bot", "¿Deseas hacer otra predicción? (sí/no)"))

        # ⚠️ Desvinculamos Enter de enviar_respuesta y lo ligamos a reiniciar_o_salir
        self.entry.unbind("<Return>")
        self.entry.bind("<Return>", self.reiniciar_o_salir)

    # === REINICIO O SALIDA ===
    def reiniciar_o_salir(self, event=None):
        texto_usuario = self.entry.get().strip()
        if not texto_usuario:
            self.mostrar_mensaje("bot", "Por favor responde 'sí' o 'no'.")
            return

        self.mostrar_mensaje("user", texto_usuario)
        self.entry.delete(0, "end")
        
        respuesta = normalizar(texto_usuario)
        
        if respuesta in ["si", "s", "sí"]:
            # Limpiar respuestas y reiniciar índice
            self.respuestas = {}
            self.pregunta_idx = 0
            
            # ⚡ Rebindea Enter a enviar_respuesta
            self.entry.unbind("<Return>")
            self.entry.bind("<Return>", self.enviar_respuesta)
            
            self.root.after(500, lambda: self.mostrar_mensaje("bot", "Perfecto, hagamos otra predicción! 😄"))
            self.root.after(1500, lambda: self.mostrar_mensaje("bot", self.preguntas[self.pregunta_idx]))
            
        elif respuesta in ["no", "n"]:
            self.mostrar_mensaje("bot", "👋 ¡Gracias por usar el asistente de predicción de salario! Hasta pronto.")
            self.entry.configure(state="disabled")
            
        else:
            self.mostrar_mensaje("bot", "Por favor responde 'sí' o 'no'.")
    
# === EJECUCIÓN ===
if __name__ == "__main__":
    # Extraemos niveles educativos y cargos desde el CSV.
    niveles_educativos = df['Education_Level'].dropna().unique().tolist()
    niveles_educativos.sort()
    cargos = df['Job_Title'].dropna().unique().tolist()
    cargos.sort()

    root = ctk.CTk()
    app = ChatSalarioApp(root, best_models, niveles_educativos, cargos)
    root.mainloop()

# ===================================================================================================================

# Primer ejemplo de uso.

# Ingrese la edad del empleado: 25
# Ingrese los años de experiencia: 2
# Ingrese el género (Male/Female): Male
# Ingrese el nivel educativo (por ejemplo, Bachelor, Master, PhD): Bachelor
# Ingrese el cargo (por ejemplo, Data Analyst): Data Analyst
# Elija el modelo para la predicción (default: Random Forest): Random Forest

# Segundo ejemplo de uso.

# Ingrese la edad del empleado: 45
# Ingrese los años de experiencia: 20
# Ingrese el género (Male/Female): Female
# Ingrese el nivel educativo (por ejemplo, Bachelor, Master, PhD): Master
# Ingrese el cargo (por ejemplo, Data Analyst): Senior Manager
# Elija el modelo para la predicción (default: Random Forest): Gradient Boosting