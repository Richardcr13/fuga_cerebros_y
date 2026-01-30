
import pandas as pd
import numpy as np
from scipy import stats
from sklearn.linear_model import LinearRegression
import matplotlib.pyplot as plt
import seaborn as sns

class total_migrantes:

    def __init__(self):
        self.factor_stem = 0.18
        pass

    def read_data(self):

        anios = list(range(2010,2023))
        migrantes_e = [28.0,28.0,28.2,28.1,28.6,30.1,33.2,34.2,33.6,34.2,34.9,33.0,37.0]

        data = {
            'anios':anios,
            'cantidad_migrantes_e':migrantes_e
        }

        df = pd.DataFrame(data)
        df['cantidad_migrantes_e'] = (df['cantidad_migrantes_e']*1000).astype('Int32')
        df['migrantes_stem_mexico_estimados'] = (df['cantidad_migrantes_e']*self.factor_stem).astype('Int32')
        
        print(df)
        df_data_predict = self.predice_data(df['anios'],df['cantidad_migrantes_e'])
        df_final = pd.concat([df,df_data_predict],ignore_index=True)
        print(df_final)

        plt.style.use('dark_background')
        plt.figure(figsize=(12,6))

        plt.plot(df_final['anios'][:13],df_final['cantidad_migrantes_e'][:13],marker = 'o',color='#00a8ff',linewidth=3,label='Datos Reales (BBVA Research)')
        plt.plot(df_final['anios'][12:],df_final['cantidad_migrantes_e'][12:], marker='s',linestyle='--', color='#ff4757',linewidth = 2, label = 'Proyección modelo real')
        plt.fill_between(df_final['anios'][11:],
                         
                         df_final['cantidad_migrantes_e'][11:] - 1506.38,
                         df_final['cantidad_migrantes_e'][11:] + 1506.38,
                         color='gray', alpha = 0.3, label ='Margen de Volatilidad (Riesgo)' )
        plt.title('Proyección de Especialistas: ¿Crecimiento o Decremento?', fontsize=16, pad=20)
        plt.xlabel('Año', fontsize=12)
        plt.ylabel('Número de Especialistas (Origen)', fontsize=12)
        plt.xticks(df_final['anios']) # Para que aparezcan todos los años en el eje X
        plt.grid(True, linestyle='--', alpha=0.2)
        plt.legend()
#
        # Añadir una anotación sobre el posible decremento
        plt.annotate('Posible Decremento\n(Riesgo Estadístico)', 
                     xy=(2026, 36391), xytext=(2023, 32000),
                     arrowprops=dict(facecolor='white', shrink=0.05),
                     fontsize=10, color='yellow')
#
        plt.tight_layout()
        plt.show()


        #Ciencia, Tecnología, Ingeniería y Matemáticas

    def predice_data(self,anios,cantidad_migrantes_e):
        #print(anios,cantidad_migrantes_e)
        anios_predict = [2023,2024,2025,2026]
        a_anios = np.array(anios).reshape(-1,1)
        y_migrantes = np.array(cantidad_migrantes_e.to_list())
        print(y_migrantes)
        print(type(cantidad_migrantes_e))
        modelo = LinearRegression()
        modelo.fit(a_anios,y_migrantes)
        pendiente = modelo.coef_[0]
        if pendiente < 0:
             # Si es menor a 0, la línea apunta hacia abajo. 
            # Usamos abs() para que el número se vea positivo en el texto (ej. "baja 5" en lugar de "baja -5").
            print(f"Hay un decremento sistemático de {abs(pendiente):.2f} personas por año.")
        else:
             # Si es mayor a 0, la línea apunta hacia arriba.
            print(f"La tendencia sigue siendo al alza con {pendiente:.2f} personas extra cada año.")

        #----- Cálculo del contexto de crecimiento --------

        variacion_pocentual = (pendiente/y_migrantes.mean())*100
        print(f'El crecimiento anual representa un {variacion_pocentual:.2f}% del promedio total')

        # ----Cáculo de inestabilidad (valoatilidad) -----------
        #resta los años, por ejemplo: 2011-2010, 2012-2011, 2013-2014, etc, para ver los saltos reales
        cambios_reales = np.diff(y_migrantes)
        #calculamos la desviacin estándar de esos saltos. Esto mide que tan "erraticos" son los datos
        std_cambio = np.std(cambios_reales)
        print(f'La volatilidad del crecimiento es de: {std_cambio:.2f}')

        if std_cambio > pendiente:
            print(f'El modelo es inestable: existe riesgo estadistico de decremento')
        else:
            print(f'La tendencia al alza es estadisticamente sólida')

        
        # --Margen de error para el 2026
        n = len(a_anios)
        dof = n-2
        t_score = stats.t.ppf(0.95,dof)

        residuales = y_migrantes - modelo.predict(a_anios)
        std_error = np.sqrt(np.sum(residuales**2)/ dof)

        #el margen final: combinamos la certeza (t_score) con el error historico
        margen = t_score * std_error

        print(f'Para 2026, el valor real estrá entre {39216 - margen:.2f} y {39216 + margen:.2f}')
        

        list_val_pred = []
        for a in anios_predict:
            predict = modelo.predict([[a]])
            print(f'Fuga de cerebros en el año {a} fue de {predict}')
            list_val_pred.append(predict[0])
        data = {
            'anios': anios_predict,
            'cantidad_migrantes_e':list_val_pred,
            'migrantes_stem_mexico_estimados': [i * self.factor_stem for i in list_val_pred]
        }

        df = pd.DataFrame(data)
        print(df)
        return df


    