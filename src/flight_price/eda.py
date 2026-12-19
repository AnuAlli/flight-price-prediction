import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

def make_figures(df,out):
    out=Path(out); out.mkdir(parents=True,exist_ok=True)
    fig,ax=plt.subplots(figsize=(8,5)); sns.histplot(df.price,bins=60,ax=ax); ax.set(xlabel='Ticket price',ylabel='Flights',title='Ticket price distribution'); fig.tight_layout(); fig.savefig(out/'price_distribution.png',dpi=150); plt.close(fig)
    fig,ax=plt.subplots(figsize=(8,5)); sns.lineplot(data=df.groupby('days_left',as_index=False).price.median(),x='days_left',y='price',ax=ax); ax.set(title='Median price by days before departure'); fig.tight_layout(); fig.savefig(out/'price_by_days_left.png',dpi=150); plt.close(fig)
    fig,ax=plt.subplots(figsize=(10,5)); sns.boxplot(data=df,x='departure_time',y='price',showfliers=False,ax=ax); ax.set(title='Price by departure time',xlabel='Departure time'); fig.tight_layout(); fig.savefig(out/'price_by_departure.png',dpi=150); plt.close(fig)
    routes=df.groupby(['source_city','destination_city']).size().nlargest(3).index
    sub=df.set_index(['source_city','destination_city']).loc[routes].reset_index()
    fig,ax=plt.subplots(figsize=(10,5)); sns.barplot(data=sub,x='airline',y='price',hue='source_city',estimator='median',errorbar=None,ax=ax); ax.set(title='Median price on three busiest routes',ylabel='Median price'); ax.tick_params(axis='x',rotation=30); fig.tight_layout(); fig.savefig(out/'busy_routes_airline.png',dpi=150); plt.close(fig)
